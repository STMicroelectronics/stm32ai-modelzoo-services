# Arc Fault Detection model benchmarking

AFD can benchmark supported Keras, TFLite, and ONNX models. Benchmarking does not load a dataset. The [shared benchmarking guide](../common/benchmarking.md) explains tool setup, target selection, commands, and results.

Start with the [AFD benchmarking configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/benchmarking_config.yaml). Select a registered pretrained model by name or replace the `model` section with `model_path: <path-to-your-model>`, and configure the board and the tools: local tools, or the [ST Edge AI Model Bench](https://edgeai.st.com/model-bench/) with `tools.stedgeai.on_cloud: True`.

For a walkthrough, see [How to quickly benchmark a model](../tutorials/how_to_quickly_benchmark_a_model.md). To quantize before benchmarking, use the [AFD chain_qb configuration](https://github.com/STMicroelectronics/stm32ai-modelzoo-services/blob/main/arc_fault_detection/config_file_examples/chain_qb_config.yaml) and representative calibration data.
