"""Read-only adapter gates using the installed real FAIE demonstration checkpoint."""
import hashlib
import importlib.util
import os
from pathlib import Path
import unittest

SOURCE = Path(os.environ.get('FAIE_STUDIO_MEMORY_MODULE',str(Path(__file__).parents[1]/'integration'/'faie_studio_memory.py')))
spec=importlib.util.spec_from_file_location('faie_studio_memory', SOURCE)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
CHECKPOINT=Path(r'E:\ABU\FAIE2\registry\semantic_memory\controlled_2026-11-17')
CLI=Path(r'E:\ABU\FAIE2\tools\faie_memory.py')


class StudioMemoryTests(unittest.TestCase):
    def setUp(self): self.memory=module.StudioMemory(CLI,CHECKPOINT)

    def test_actual_learned_query_and_checkpoint_unchanged(self):
        names=('facts.bin','edges.bin','encoder.bin')
        before={n:hashlib.sha256((CHECKPOINT/n).read_bytes()).hexdigest() for n in names}
        answer=self.memory.query({'query':'source of water'})
        self.assertTrue(answer['found'])
        self.assertEqual('learned',answer['reason'])
        self.assertEqual('spring',answer['value'])
        self.assertEqual(answer['weights_before_sha256'],answer['weights_after_sha256'])
        after={n:hashlib.sha256((CHECKPOINT/n).read_bytes()).hexdigest() for n in names}
        self.assertEqual(before,after)

    def test_actual_ambiguous_arabic_abstains(self):
        answer=self.memory.query({'query':'عين'})
        self.assertFalse(answer['found'])
        self.assertEqual('ambiguous_root',answer['reason'])

    def test_only_query_field_accepted(self):
        for payload in [{'query':'source of water','checkpoint':'elsewhere'}, {'query':'x','feedback':[]}, {'query':'x','cli':'bad'}, ['x'], None]:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError): self.memory.query(payload)

    def test_invalid_or_oversized_query_refused(self):
        for query in ['', '   ', None, 7, 'ع'*2049]:
            with self.subTest(query_type=type(query).__name__):
                with self.assertRaises(ValueError): self.memory.query({'query':query})

    def test_unconfigured_memory_is_explicit(self):
        memory=module.StudioMemory(None,None)
        self.assertFalse(memory.status()['available'])
        self.assertEqual('read-only',memory.status()['mode'])
        with self.assertRaises(ValueError): memory.query({'query':'source of water'})


if __name__=='__main__': unittest.main(verbosity=2)
