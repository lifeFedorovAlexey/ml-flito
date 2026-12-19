import unittest
from inference_runtime import default_compile_enabled, select_sampler


class Model:
    def plain(self, value):
        return value + 1

    def decorated(self, value):
        raise AssertionError("Compiled sampler must not run in eager mode")


def raw(self, value):
    return self.plain(value)


Model.decorated._torchdynamo_orig_callable = raw


class Wrapper:
    def __init__(self, model):
        self._orig_mod = model

    def decorated(self, value):
        return value * 2


class InferenceRuntimeTests(unittest.TestCase):
    def test_defaults(self):
        self.assertFalse(default_compile_enabled("win32"))
        self.assertTrue(default_compile_enabled("linux"))
        self.assertTrue(default_compile_enabled("darwin"))

    def test_eager_bypasses_decorator_and_binds_model(self):
        self.assertEqual(select_sampler(Model(), "decorated", False)(3), 4)

    def test_eager_unwraps_model(self):
        self.assertEqual(select_sampler(Wrapper(Model()), "decorated", False)(3), 4)

    def test_compile_mode_preserves_wrapper(self):
        self.assertEqual(select_sampler(Wrapper(Model()), "decorated", True)(3), 6)

    def test_uncompiled_method_still_works(self):
        self.assertEqual(select_sampler(Model(), "plain", False)(3), 4)


if __name__ == "__main__":
    unittest.main()
