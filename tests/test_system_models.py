"""Component and integration contracts for the numerical tri-domain platform.

Run from Code with the project's Conda environment::

    conda run -n rlenv python -m unittest discover -s tests -p 'test_system*.py' -v
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from campe.aerial import AerialConfig, UAVModel
from campe.config import DomainConfig, SimConfig
from campe.environment import PursuitEnv
from campe.messaging import MessageQueue, Packet, RadioConfig, RadioLink
from campe.tridomain import TriDomainConfig, TriDomainEnv, run_system_episode


class AerialModelTests(unittest.TestCase):
    def make_uav(self, **overrides):
        config = replace(AerialConfig(), **overrides)
        return UAVModel(config, arena_size=200.0, initial_xy=np.array([100.0, 100.0]), seed=7)

    def test_hover_remains_at_commanded_position(self):
        uav = self.make_uav()
        start = uav.pos.copy()
        for _ in range(100):
            uav.advance(0.05, waypoint=start)
        np.testing.assert_allclose(uav.pos, start, atol=1e-12)
        np.testing.assert_allclose(uav.vel, np.zeros(3), atol=1e-12)
        self.assertGreater(uav.energy, 0.0)

    def test_waypoint_tracking_respects_speed_and_acceleration(self):
        uav = self.make_uav()
        destination = np.array([145.0, 125.0, 55.0])
        for _ in range(400):
            previous_velocity = uav.vel.copy()
            uav.advance(0.05, waypoint=destination)
            self.assertLessEqual(float(np.linalg.norm(uav.vel)), 8.0 + 1e-9)
            acceleration = (uav.vel - previous_velocity) / 0.05
            self.assertLessEqual(float(np.linalg.norm(acceleration)), 3.0 + 1e-8)
            self.assertTrue(np.isfinite(uav.pos).all())
        self.assertLess(float(np.linalg.norm(uav.pos - destination)), 0.5)

    def test_altitude_and_horizontal_boundaries(self):
        uav = self.make_uav()
        for waypoint in (np.array([-30.0, 230.0, 120.0]), np.array([230.0, -30.0, -20.0])):
            for _ in range(500):
                uav.advance(0.05, waypoint=waypoint)
                self.assertTrue(np.all(uav.pos[:2] >= 0.0))
                self.assertTrue(np.all(uav.pos[:2] <= 200.0))
                self.assertGreaterEqual(float(uav.pos[2]), 10.0)
                self.assertLessEqual(float(uav.pos[2]), 80.0)

    def test_hover_recovers_after_finite_wind_disturbance(self):
        uav = self.make_uav()
        destination = uav.pos.copy()
        for _ in range(80):
            uav.advance(0.05, waypoint=destination, wind=np.array([1.0, -0.5, 0.0]))
        for _ in range(400):
            uav.advance(0.05, waypoint=destination, wind=np.zeros(3))
        self.assertLess(float(np.linalg.norm(uav.pos - destination)), 0.5)

    def test_pinhole_projection_and_field_of_view(self):
        uav = self.make_uav()
        np.testing.assert_allclose(uav.project(np.array([100.0, 100.0])), [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(uav.project(np.array([110.0, 100.0])), [0.25, 0.0], atol=1e-12)
        self.assertIsNone(uav.project(np.array([150.0, 100.0])))

    def test_noiseless_visible_observation(self):
        uav = self.make_uav(camera_noise=0.0, surface_noise=0.0, detection_base=1.0,
                            attenuation=0.0, sea_state=0.0)
        target = np.array([105.0, 104.0])
        current = np.array([0.3, -0.2])
        observation = uav.observe(target, np.array([99.0, 100.0]), current, 0.0)
        np.testing.assert_allclose(observation['target'], target, atol=1e-12)
        np.testing.assert_allclose(observation['surface_current'], current, atol=1e-12)
        self.assertEqual(observation['time'], 0.0)
        self.assertGreater(observation['confidence'], 0.0)

    def test_depth_occlusion_and_field_of_view_produce_misses(self):
        for target, depth, occluded in (
            (np.array([100.0, 100.0]), 9.0, False),
            (np.array([100.0, 100.0]), 5.0, True),
            (np.array([190.0, 190.0]), 5.0, False),
        ):
            with self.subTest(depth=depth, occluded=occluded, target=target):
                uav = self.make_uav(detection_base=1.0, attenuation=0.0, sea_state=0.0)
                observation = uav.observe(target, np.array([100.0, 100.0]), np.zeros(2),
                                          0.0, target_depth=depth, occluded=occluded)
                self.assertIsNone(observation['target'])
                self.assertEqual(observation['confidence'], 0.0)

    def test_noise_statistics_follow_reported_covariance(self):
        uav = self.make_uav(detection_base=1.0, attenuation=0.0, sea_state=0.0)
        target = np.array([100.0, 100.0])
        errors = []
        covariance = None
        for index in range(1200):
            observation = uav.observe(target, target, np.zeros(2), index * 0.5)
            self.assertIsNotNone(observation['target'])
            errors.append(observation['target'] - target)
            covariance = observation['target_cov']
        error = np.asarray(errors)
        self.assertLess(float(np.linalg.norm(error.mean(axis=0))), 0.08)
        np.testing.assert_allclose(error.var(axis=0), np.diag(covariance), rtol=0.15, atol=0.01)

    def test_missed_detection_does_not_shift_later_sensor_noise(self):
        first = self.make_uav(detection_base=1.0, attenuation=0.0, sea_state=0.0)
        second = self.make_uav(detection_base=1.0, attenuation=0.0, sea_state=0.0)
        target = np.array([100.0, 100.0])
        first.observe(target, target, np.zeros(2), 0.0, occluded=True)
        second.observe(target, target, np.zeros(2), 0.0)
        recovered = first.observe(target, target, np.zeros(2), 0.5)
        reference = second.observe(target, target, np.zeros(2), 0.5)
        np.testing.assert_array_equal(recovered['target'], reference['target'])
        np.testing.assert_array_equal(recovered['surface_current'], reference['surface_current'])


class MessageModelTests(unittest.TestCase):
    def packet(self, seq=0, arrival=1.0, sampled=0.0, sent=0.1, receiver='usv'):
        return Packet(seq=seq, kind='observation', source='uav', receiver=receiver,
                      sampled_at=sampled, sent_at=sent, arrived_at=arrival,
                      bytes=256, payload={'position': np.array([1.0, 2.0])})

    def test_packets_cannot_be_read_before_arrival(self):
        queue = MessageQueue()
        packet = self.packet()
        queue.enqueue(packet)
        self.assertEqual(queue.pop_due(0.999), [])
        received = queue.pop_due(1.0)
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].sampled_at, 0.0)
        self.assertEqual(queue.pop_due(2.0), [])

    def test_arrival_order_and_receiver_filter(self):
        queue = MessageQueue()
        queue.enqueue(self.packet(seq=0, arrival=2.0))
        queue.enqueue(self.packet(seq=1, arrival=1.0))
        queue.enqueue(self.packet(seq=2, arrival=0.5, receiver='uav'))
        self.assertEqual([p.seq for p in queue.pop_due(3.0, receiver='usv')], [1, 0])
        self.assertEqual([p.seq for p in queue.pop_due(3.0)], [2])

    def test_queue_copies_payload_at_send_time(self):
        queue = MessageQueue()
        packet = self.packet()
        queue.enqueue(packet)
        packet.payload['position'][0] = 99.0
        received = queue.pop_due(1.0)[0]
        np.testing.assert_array_equal(received.payload['position'], [1.0, 2.0])

    def test_invalid_timestamp_order_is_rejected(self):
        with self.assertRaises(ValueError):
            self.packet(sampled=0.2, sent=0.1)
        with self.assertRaises(ValueError):
            self.packet(sent=1.2, arrival=1.0)
        link = RadioLink(RadioConfig(), seed=3, queue=MessageQueue())
        with self.assertRaises(ValueError):
            self.send(link, time=0.0, sampled_at=0.1)

    def send(self, link, **overrides):
        arguments = dict(distance=0.0, time=0.0, sampled_at=0.0,
                         payload={'position': [1.0, 2.0]}, kind='observation',
                         source='uav', receiver='usv')
        arguments.update(overrides)
        return link.send(**arguments)

    def test_radio_delay_includes_serialization_and_processing(self):
        config = replace(RadioConfig(), processing_delay=0.02, jitter=0.0, base_loss=0.0)
        link = RadioLink(config, seed=3, queue=MessageQueue())
        packet = self.send(link)
        self.assertIsNotNone(packet)
        self.assertAlmostEqual(packet.arrived_at - packet.sent_at,
                               0.02 + config.packet_bytes / config.bandwidth, places=12)

    def test_blackout_and_out_of_range_drop_packets(self):
        for overrides in ({'blackout': True}, {'distance': 301.0}):
            link = RadioLink(replace(RadioConfig(), base_loss=0.0), seed=3, queue=MessageQueue())
            self.assertIsNone(self.send(link, **overrides))
            self.assertEqual(link.queue.pop_due(5.0), [])

    def test_zero_and_total_packet_loss(self):
        reliable = RadioLink(replace(RadioConfig(), base_loss=0.0), seed=3, queue=MessageQueue())
        failed = RadioLink(replace(RadioConfig(), base_loss=1.0), seed=3, queue=MessageQueue())
        self.assertIsNotNone(self.send(reliable))
        self.assertIsNone(self.send(failed))

    def test_bidirectional_radio_packets_share_slot_budget(self):
        config = replace(RadioConfig(), bandwidth=1024.0, packet_bytes=256, base_loss=0.0)
        queue = MessageQueue()
        link = RadioLink(config, seed=3, queue=queue, slot_duration=0.5)
        self.assertIsNotNone(self.send(link))
        self.assertIsNotNone(self.send(link, source='usv', receiver='uav'))
        self.assertIsNone(self.send(link))
        self.assertEqual(sum(p.bytes for p in queue.pop_due(5.0)), 512)
        self.assertIsNotNone(self.send(link, time=0.5, sampled_at=0.5))

    def test_insufficient_slot_capacity_prevents_transmission(self):
        config = replace(RadioConfig(), bandwidth=100.0, packet_bytes=256, base_loss=0.0)
        link = RadioLink(config, seed=3, queue=MessageQueue())
        self.assertIsNone(self.send(link))


class TriDomainModelTests(unittest.TestCase):
    def make_env(self, steps=20, **overrides):
        config = replace(TriDomainConfig(), **overrides)
        return TriDomainEnv(SimConfig(max_steps=steps), tri_config=config, seed=5)

    def step(self, env, command=None):
        if command is None:
            command = np.zeros((env.cfg.n_auv, 2))
        return env.step(command, DomainConfig(), planner='fixed', drift=0.0)

    def test_adding_uav_preserves_external_random_streams(self):
        original = PursuitEnv(SimConfig(max_steps=20), seed=5)
        extended = self.make_env()
        for name in ('channel_draws', 'sensor_fault_draws', 'sensor_auv_noise',
                     'sensor_target_noise', 'local_observation_noise'):
            np.testing.assert_array_equal(getattr(original, name), getattr(extended, name))
        np.testing.assert_array_equal(original.auv_pos, extended.auv_pos)
        np.testing.assert_array_equal(original.target_pos, extended.target_pos)

    def test_controller_reads_cache_instead_of_true_geometry(self):
        env = self.make_env()
        before = env.controller_info()
        observation = env.observe(DomainConfig())
        env.auv_pos += 15.0
        env.target_pos += np.array([20.0, -10.0])
        self.assertEqual(env.controller_info(), before)
        updated = env.observe(DomainConfig())
        for name in ('self_pos', 'team_pos', 'target_pos', 'target_vel'):
            np.testing.assert_array_equal(updated[name], observation[name])

    def test_start_of_step_packets_use_usv_position_before_motion(self):
        aerial = replace(AerialConfig(), camera_noise=0.0, surface_noise=0.0)
        env = self.make_env(aerial=aerial)
        initial_usv = env.usv_pos.copy()
        initial_auv = env.auv_pos.copy()
        initial_uav = env.uav.pos.copy()
        with patch.object(env.radio, 'send', wraps=env.radio.send) as send:
            env.step(np.zeros_like(env.auv_pos), DomainConfig(), planner='full_mpc', drift=0.0)
        waypoint_send = next(call.kwargs for call in send.call_args_list
                             if call.kwargs['kind'] == 'uav_waypoint')
        np.testing.assert_array_equal(waypoint_send['payload']['waypoint'][:2], initial_usv)
        self.assertEqual(waypoint_send['sampled_at'], 0.0)
        self.assertAlmostEqual(waypoint_send['distance'],
                               float(np.linalg.norm(initial_uav - np.r_[initial_usv, 0.0])))
        np.testing.assert_array_equal(env._camera_observation['usv_pos'], initial_usv)
        acoustic = next(event for event in env.message_queue.events
                        if event['event'] == 'send' and event['kind'] == 'acoustic_command'
                        and event['receiver'] == 'auv0')
        distance = float(np.sqrt(np.sum((initial_auv[0] - initial_usv) ** 2)
                                 + env.tri_config.acoustic_depth ** 2))
        expected_delay = (env.tri_config.acoustic_downlink_bytes / env.cfg.total_bandwidth
                          + distance / env.tri_config.acoustic_speed
                          + env.tri_config.acoustic_processing
                          + env.acoustic_jitter[0, 0, 0, 0])
        self.assertAlmostEqual(acoustic['arrived_at'] - acoustic['sent_at'], expected_delay)
        self.assertGreater(float(np.linalg.norm(env.usv_pos - initial_usv)), 0.1)

    def test_integrated_camera_period_matches_control_sampling_grid(self):
        for period in (0.25, 0.75):
            with self.subTest(period=period):
                aerial = replace(AerialConfig(), camera_period=period)
                with self.assertRaisesRegex(ValueError, 'integer multiple'):
                    self.make_env(aerial=aerial)
        env = self.make_env(aerial=replace(AerialConfig(), camera_period=1.0))
        for _ in range(4):
            self.step(env)
        self.assertEqual(env.camera_observations, 2)
        self.assertEqual(env.trace_rows[-1]['camera_sampled_at'], 1.0)

    def test_first_command_waits_for_acoustic_delivery(self):
        env = self.make_env(acoustic_processing=2.0)
        command = np.full((env.cfg.n_auv, 2), 1.0)
        self.step(env, command)
        np.testing.assert_array_equal(env.last_executed_command, np.zeros_like(command))
        for _ in range(8):
            self.step(env, command)
        self.assertTrue(np.any(env.command_received_at >= 0.0))
        received = env.command_received_at >= 0.0
        self.assertTrue(np.all(env.command_received_at[received] > env.command_sampled_at[received]))

    def test_acoustic_blackout_prevents_commands_and_recovers(self):
        env = self.make_env(steps=20, fault='acoustic_blackout', fault_start=0.0, fault_end=2.0)
        command = np.full((env.cfg.n_auv, 2), 1.0)
        for _ in range(4):
            self.step(env, command)
            np.testing.assert_array_equal(env.last_executed_command, np.zeros_like(command))
        for _ in range(12):
            self.step(env, command)
        self.assertTrue(np.any(env.command_received_at >= 2.0))
        self.assertGreater(float(np.linalg.norm(env.last_executed_command)), 0.0)

    def test_timeout_releases_old_command_during_prolonged_blackout(self):
        env = self.make_env(steps=24, fault='acoustic_blackout', fault_start=2.0,
                            fault_end=20.0, command_timeout=2.0)
        command = np.full((env.cfg.n_auv, 2), 1.0)
        for _ in range(4):
            self.step(env, command)
        self.assertTrue(np.any(env.command_received_at >= 0.0))
        for _ in range(12):
            self.step(env, command)
        np.testing.assert_array_equal(env.last_executed_command, np.zeros_like(command))

    def test_acoustic_and_radio_bytes_respect_shared_budgets(self):
        env = self.make_env(steps=30)
        command = np.full((env.cfg.n_auv, 2), 2.0)
        for _ in range(30):
            previous_bytes = env.control_bytes + env.learning_bytes
            env.step(command, DomainConfig(packet_loss=0.5, burst_loss=0.6),
                     planner='full_mpc', drift=0.5, learning_active=1.0)
            total_bytes = env.control_bytes + env.learning_bytes - previous_bytes
            self.assertLessEqual(total_bytes, env.cfg.total_bandwidth * env.cfg.dt + 1e-8)
            slot = env.acoustic_slot_bytes[-1]
            self.assertLessEqual(slot['bytes'], slot['budget'] + 1e-8)
        for used in env.radio.slot_bytes.values():
            self.assertLessEqual(used, env.tri_config.radio.bandwidth * env.cfg.dt + 1e-8)

    def test_platform_motion_preserves_usv_budget_and_auv_command_limit(self):
        env = self.make_env(steps=30)
        initial_auv = env.auv_pos.copy()
        initial_uav = env.uav.pos.copy()
        command = np.full((env.cfg.n_auv, 2), 12.0)
        for _ in range(30):
            previous_usv = env.usv_pos.copy()
            env.step(command, DomainConfig(), planner='full_mpc', drift=0.0)
            displacement = float(np.linalg.norm(env.usv_pos - previous_usv))
            self.assertLessEqual(displacement, env.cfg.usv_max_speed * env.cfg.dt + 1e-9)
            self.assertLessEqual(env.usv_distance, env.cfg.usv_movement_budget + 1e-9)
            self.assertTrue(np.all(np.linalg.norm(env.last_executed_command, axis=1)
                                   <= env.cfg.auv_max_speed + 1e-9))
            self.assertTrue(np.all(np.linalg.norm(env.auv_vel, axis=1)
                                   <= env.cfg.auv_max_speed + 1e-9))
        self.assertGreater(env.usv_distance, 0.0)
        self.assertGreater(float(np.linalg.norm(env.auv_pos - initial_auv)), 1.0)
        self.assertGreater(float(np.linalg.norm(env.uav.pos - initial_uav)), 0.1)

    def test_stale_acoustic_state_and_command_cannot_overwrite_newer_cache(self):
        env = self.make_env()
        env.step_id = 5
        position = np.array([80.0, 81.0])
        target = np.array([100.0, 101.0])
        for seq, sampled, arrival, own, action in (
            (1000, 2.0, 2.1, position, np.array([1.0, 0.0])),
            (1001, 1.0, 2.2, position + 20.0, np.array([-1.0, 0.0])),
        ):
            state = Packet(seq, 'acoustic_state', 'auv0', 'usv', sampled, sampled,
                           arrival, 512, {'auv': own, 'target': target,
                                          'covariance': np.eye(2), 'agent': 0})
            control = Packet(seq + 100, 'acoustic_command', 'usv', 'auv0', sampled,
                             sampled, arrival, 128, {'action': action, 'evidence': []})
            env.message_queue.enqueue(state)
            env.message_queue.enqueue(control)
        env._deliver_due(2.5)
        np.testing.assert_array_equal(env.cached_auv[0], position)
        np.testing.assert_array_equal(env.received_commands[0], [1.0, 0.0])
        self.assertEqual(env.auv_sampled_at[0], 2.0)
        self.assertEqual(env.command_sampled_at[0], 2.0)
        stale = [event['seq'] for event in env.message_queue.events if event['event'] == 'stale']
        self.assertCountEqual(stale, [1001, 1101])

    def test_radio_blackout_preserves_missing_cache_and_recovery_delivers_observations(self):
        radio = replace(RadioConfig(), base_loss=0.0, range_m=1e9)
        env = self.make_env(fault='rf_blackout', fault_start=0.0, fault_end=2.0, radio=radio)
        for _ in range(4):
            self.step(env)
            self.assertIsNone(env.surface_observation)
            self.assertTrue(env.trace_rows[-1]['camera_valid'])
            self.assertFalse(env.trace_rows[-1]['surface_valid'])
            self.assertEqual(env.trace_rows[-1]['surface_current_x'], 0.0)
            self.assertEqual(env.trace_rows[-1]['surface_current_y'], 0.0)
        for _ in range(6):
            self.step(env)
        self.assertIsNotNone(env.surface_observation)
        self.assertTrue(env.trace_rows[-1]['surface_valid'])
        accepted = [event for event in env.message_queue.events
                    if event['event'] == 'consume' and event['kind'] == 'aerial_observation']
        self.assertTrue(accepted)
        self.assertTrue(all(event['sampled_at'] >= 2.0 for event in accepted))

    def test_visual_occlusion_ends_with_new_target_measurements(self):
        aerial = replace(AerialConfig(), target_depth=0.0, attenuation=0.0,
                         sea_state=0.0, detection_base=1.0, camera_noise=0.0)
        radio = replace(RadioConfig(), base_loss=0.0, range_m=1e9)
        env = self.make_env(fault='visual_occlusion', fault_start=0.0, fault_end=2.0,
                            aerial=aerial, radio=radio)
        env.uav.pos[:2] = env.target_pos
        for _ in range(4):
            self.step(env)
            self.assertEqual(env.camera_detections, 0)
            self.assertTrue(env.trace_rows[-1]['camera_valid'])
            self.assertFalse(env.trace_rows[-1]['camera_detected'])
            self.assertEqual(env.trace_rows[-1]['camera_target_x'], 0.0)
            self.assertEqual(env.trace_rows[-1]['camera_target_y'], 0.0)
        for _ in range(6):
            self.step(env)
        self.assertGreater(env.camera_detections, 0)
        self.assertIn('uav', env._target_samples)
        self.assertGreaterEqual(env._target_samples['uav']['sampled_at'], 2.0)

    def test_radio_evidence_reaches_commands_after_each_required_delivery(self):
        aerial = replace(AerialConfig(), target_depth=0.0, attenuation=0.0,
                         sea_state=0.0, detection_base=1.0, camera_noise=0.0)
        radio = replace(RadioConfig(), base_loss=0.0, range_m=1e9)
        env = self.make_env(aerial=aerial, radio=radio)
        env.uav.pos[:2] = env.target_pos
        for _ in range(10):
            self.step(env, np.full((env.cfg.n_auv, 2), 1.0))
        consumes = [event for event in env.message_queue.events if event['event'] == 'consume']
        aerial_events = {f"{event['source']}/{event['receiver']}/{event['kind']}/{event['seq']}": event
                         for event in consumes if event['kind'] == 'aerial_observation'}
        linked_commands = 0
        for command in consumes:
            if command['kind'] != 'acoustic_command':
                continue
            for evidence in command['evidence']:
                if evidence not in aerial_events:
                    continue
                observation = aerial_events[evidence]
                self.assertLessEqual(observation['sampled_at'], observation['sent_at'])
                self.assertLessEqual(observation['sent_at'], observation['arrived_at'])
                self.assertLessEqual(observation['arrived_at'], observation['consumed_at'])
                self.assertLessEqual(observation['consumed_at'], command['sampled_at'])
                self.assertLessEqual(command['sampled_at'], command['sent_at'])
                self.assertLess(command['sent_at'], command['arrived_at'])
                self.assertLessEqual(command['arrived_at'], command['consumed_at'])
                linked_commands += 1
        self.assertGreater(linked_commands, 0)
        command_receipts = {(event['source'], event['receiver'], event['seq']): event
                            for event in consumes if event['kind'] == 'acoustic_command'}
        executions = [event for event in env.message_queue.events if event['event'] == 'execute']
        self.assertTrue(executions)
        for execution in executions:
            receipt = command_receipts[(execution['source'], execution['receiver'], execution['seq'])]
            self.assertLessEqual(receipt['consumed_at'], execution['executed_at'])
            self.assertAlmostEqual(execution['executed_at'] / env.cfg.dt,
                                   round(execution['executed_at'] / env.cfg.dt))

    def test_reset_replays_states_and_message_events(self):
        env = self.make_env()
        command = np.full((env.cfg.n_auv, 2), 1.0)
        for _ in range(10):
            self.step(env, command)
        first_trace = [dict(row) for row in env.trace_rows]
        first_events = [dict(event) for event in env.message_queue.events]
        first_state = env.auv_pos.copy()
        env.reset()
        self.assertEqual(env.message_queue.events, [])
        np.testing.assert_array_equal(env.last_executed_command, np.zeros_like(command))
        for _ in range(10):
            self.step(env, command)
        np.testing.assert_array_equal(env.auv_pos, first_state)
        self.assertEqual(env.trace_rows, first_trace)
        self.assertEqual(env.message_queue.events, first_events)

    def test_reset_clears_previous_learning_byte_trace(self):
        env = self.make_env()
        for _ in range(4):
            env.step(np.zeros_like(env.auv_pos), DomainConfig(), planner='full_mpc',
                     drift=0.0, learning_active=1.0)
        self.assertGreater(env.learning_bytes, 0.0)
        self.assertGreater(env.trace_rows[-1]['learning_bytes_step'], 0.0)
        env.reset()
        self.assertEqual(env.learning_bytes, 0.0)
        for column in ('control_bytes_step', 'learning_bytes_step', 'total_bytes_step'):
            self.assertEqual(env.trace_rows[0][column], 0.0)
        env.step(np.zeros_like(env.auv_pos), DomainConfig(), planner='full_mpc',
                 drift=0.0, learning_active=0.0)
        self.assertEqual(env.trace_rows[-1]['learning_bytes_step'], 0.0)

    def test_episode_entrypoint_applies_requested_fault_scenario(self):
        class ZeroController:
            drift_score = 0.0
            learning_active = 0.0
            device = 'cpu'

            def __init__(self, *args, **kwargs):
                pass

            def act(self, observation, info):
                return np.zeros_like(observation['self_pos'])

            def feedback(self, *args):
                pass

            def summary(self):
                return {}

        config = replace(TriDomainConfig(), fault_start=0.0, fault_end=1.0)
        root = Path(__file__).resolve().parents[1]
        for scenario in ('visual_occlusion', 'rf_blackout', 'acoustic_blackout'):
            with self.subTest(scenario=scenario):
                with patch('campe.policy.AdaptiveController', ZeroController):
                    metrics, _, messages = run_system_episode(
                        root, SimConfig(max_steps=6), config, scenario, seed=5, device='cpu')
                self.assertEqual(metrics['scenario_fault'], scenario)
                consumed = messages[(messages['event'] == 'consume') & (messages['sampled_at'] < 1.0)]
                if scenario == 'rf_blackout':
                    self.assertFalse(consumed['kind'].eq('aerial_observation').any())
                if scenario == 'acoustic_blackout':
                    self.assertFalse(consumed['kind'].str.startswith('acoustic_').any())


if __name__ == '__main__':
    unittest.main()
