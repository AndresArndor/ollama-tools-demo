import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import gpu_monitor as gpu
import context_memory as memory
from tests.test_context_memory import G


class GpuTests(unittest.TestCase):
    def test_rc6_estimate_and_counter_reset_without_privileged_access(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);card=root/'class/drm/card1';device=card/'device';gt=card/'gt/gt0'
            device.mkdir(parents=True);gt.mkdir(parents=True)
            for name,value in [('vendor','0x8086'),('device','0x5917')]: (device/name).write_text(value)
            (gt/'rc6_enable').write_text('1');(gt/'rc6_residency_ms').write_text('1000');(gt/'rps_act_freq_mhz').write_text('900')
            inventory=[{'vendor':0x8086,'device':0x5917,'name':'Intel GPU','integrated':True}]
            with patch.object(gpu,'vulkan_inventory',return_value=inventory):
                monitor=gpu.GpuMonitor(root)
                self.assertIsNone(monitor.sample(10)[0]['busy_percent'])
                (gt/'rc6_residency_ms').write_text('1250')
                row=monitor.sample(11)[0]
                self.assertEqual(row['busy_percent'],75);self.assertTrue(row['estimated']);self.assertTrue(row['integrated'])
                self.assertEqual(row['frequency_mhz'],900)
                (gt/'rc6_residency_ms').write_text('1')
                self.assertIsNone(monitor.sample(12)[0]['busy_percent'])
                self.assertIsNone(monitor.sample(30)[0]['busy_percent'])
                (gt/'rc6_enable').write_text('0')
                self.assertEqual(monitor.sample(31)[0]['source'],'unavailable')
    def test_integrated_discrete_and_unknown_memory_classification(self):
        for devices,expected in [([{'integrated':True}],True),([{'integrated':False}],False),([],None),([{'integrated':True},{'integrated':False}],None)]:
            with patch.object(gpu,'vulkan_inventory',return_value=devices):self.assertIs(gpu.shared_gpu_memory(),expected)
    def test_shared_gpu_ram_is_guarded_and_gpu_allocation_credited_once(self):
        import requests
        from unittest.mock import Mock
        show=Mock();show.json.return_value={'model_info':{'general.architecture':'gpu','gpu.block_count':36,
            'gpu.attention.head_count_kv':8,'gpu.attention.key_length':128}}
        tags=Mock();tags.json.return_value={'models':[{'name':'test','size':3*G}]}
        ps=Mock();ps.json.return_value={'models':[{'name':'test','size':5*G,'size_vram':5*G}]}
        with patch.object(memory,'memory_usage',return_value={'total_bytes':16*G,'free_bytes':7*G}),patch.object(memory,'shared_gpu_memory',return_value=True),patch.object(memory.requests,'post',return_value=show),patch.object(memory.requests,'get',side_effect=[ps,tags,ps,tags]):
            large=memory.check_context_memory('test',65536,'http://local/api/chat')
            small=memory.check_context_memory('test',16384,'http://local/api/chat')
        self.assertFalse(large['allowed']);self.assertTrue(small['allowed']);self.assertTrue(small['shared_gpu_memory'])
        self.assertEqual(small['budget_bytes'],11*G)
