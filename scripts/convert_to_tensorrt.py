import tensorrt as trt


TRT_LOGGER = trt.Logger(
    trt.Logger.WARNING
)

ONNX_PATH = (
    "detection/best.onnx"
)

ENGINE_PATH = "best.engine"



builder = trt.Builder(
    TRT_LOGGER
)

network = builder.create_network()

parser = trt.OnnxParser(
    network,
    TRT_LOGGER
)




with open(
    ONNX_PATH,
    "rb"
) as model:

    print("Loading ONNX...")

    if not parser.parse(
        model.read()
    ):

        print(
            "ONNX parse failed"
        )

        for i in range(
            parser.num_errors
        ):
            print(
                parser.get_error(i)
            )

        raise RuntimeError



print(
    "Building TensorRT engine..."
)

config = builder.create_builder_config()

config.set_memory_pool_limit(
    trt.MemoryPoolType.WORKSPACE,
    2 << 30
)




serialized_engine = (
    builder.build_serialized_network(
        network,
        config
    )
)

if serialized_engine is None:
    raise RuntimeError(
        "Engine build failed!"
    )



with open(
    ENGINE_PATH,
    "wb"
) as f:

    f.write(
        serialized_engine
    )

print(
    f"Saved TensorRT engine:"
    f" {ENGINE_PATH}"
)