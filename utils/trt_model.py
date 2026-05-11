############################
# The following code/file has been adapted from

# Name of the external resource:: Deep Learning on the Edge Lab 5 - TensorRT Profiling 

# Link to the external resource: https://github.com/eecse6692/e6792-2026spring-assign5-dg3529/tree/main

# File: utils/yoloTRT.py
# The class and inference methodology has been adapted from the lab. 
##################################

import gc
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit 

_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTModel:
    def __init__(self, engine_path, name):
        self.name = name
        with open(engine_path, "rb") as f, trt.Runtime(_LOGGER) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"{name}: failed to deserialize engine at {engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.inputs, self.outputs, self.bindings = [], [], []
        self._device_allocs = []

        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = cuda.pagelocked_empty(trt.volume(shape), dtype)
            device = cuda.mem_alloc(host.nbytes)

            self._device_allocs.append(device)
            self.bindings.append(int(device))

            entry = {"shape": shape, "host": host, "device": device, "dtype": dtype}
            (self.inputs if self.engine.binding_is_input(i) else self.outputs).append(entry)

        if len(self.inputs) != 1:
            raise RuntimeError(f"{name}: expected exactly one input binding")

        print(f"[{name}] loaded {engine_path}  input={self.inputs[0]['shape']}")

    def infer(self, x):
        host_in = self.inputs[0]["host"]
        if x.size != host_in.size:
            raise ValueError(f"[{self.name}] input size mismatch: got {x.size}, want {host_in.size}")

        # copy input to GPU 
        np.copyto(host_in, x.ravel())
        cuda.memcpy_htod_async(self.inputs[0]["device"], host_in, self.stream)
        
        #inference 
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["device"], self.stream)
        self.stream.synchronize()
        return self.outputs

    def destroy(self):
        #clean up engines cleanly 
        for d in self._device_allocs:
            try:
                d.free()
            except Exception:
                pass
        self._device_allocs.clear()
        self.bindings.clear()
        self.inputs.clear()
        self.outputs.clear()
        del self.context
        del self.engine
        del self.stream
        gc.collect()
