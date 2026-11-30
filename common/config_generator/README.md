# ST Edge AI Model Configurator - Release Notes

### Overview

The ST Edge AI Model Configurator provides graphical interface for creating,
importing, validating, saving, and running STM32 model zoo service YAML
configurations. Forms are generated from the packaged SQLite catalog and the
operation templates available in the repository.

## Supported workflows

### Generate YAML file

- Select a use case, framework, and operation mode.
- Generate a sectioned form from the corresponding YAML template.
- Dynamically filter model, dataset, input-shape, precision, quantizer, and
  board options using catalog metadata.
- Add, remove, configure, and reorder supported data augmentation techniques.
- Browse for local files and directories with native OS dialogs.
- Preview the generated YAML before saving or launching it.
- Keep form drafts and the last selection in browser local storage.

### Import YAML file
- Import an existing YAML configuration.
- Report unknown fields, changed values, and type conflicts against the
  selected template.
- Validate configurations with the parser of the selected use case.
- Edit the imported YAML directly in the raw YAML editor until it passes
  validation.
- Switch to the structured GUI form only after the YAML has been successfully
  validated.

### Experiment execution

- Launch the selected Python script to initiate the experiment workflow directly from the UI.
- Prevent duplicate launches of an already running equivalent configuration.
- View run status, timestamps, logs, host hardware information, and available
  output artifacts.
- Stop a running experiment.
- Relaunch a previous experiment with its saved configuration.
- Discover downloadable models, checkpoints, generated code, images, metric
  files, TensorBoard data, and MLflow data when produced by the workflow.
- Request ST Edge AI Model Bench credentials at launch time when cloud execution is
  enabled by the configuration.

## Requirements

Before starting the UI, ensure that:

- Python and the repository dependencies are installed. See the repository-level `requirements.txt`.
- The catalog database is available at `common/catalog/modelzoo_catalog.sqlite`.

## Start the Packaged UI

From the repository root, run:

```bash
python run-ui.py
```

The launcher verifies that the backend and prebuilt frontend assets are present, then starts the production server. By default, the UI is available at:

```text
http://127.0.0.1:8050/st-edge-ai-model-configurator/
```

The terminal prints the effective URL when the server starts.


## Supported operation modes

Availability remains use-case and framework dependent.

### Standalone modes

- `training`
- `evaluation`
- `prediction`
- `quantization`
- `benchmarking`
- `deployment`

### Chain modes

- `chain_tqeb`: training, quantization, evaluation, benchmarking
- `chain_tqe`: training, quantization, evaluation
- `chain_eqe`: evaluation, quantization, evaluation
- `chain_eqeb`: evaluation, quantization, evaluation, benchmarking
- `chain_qd`: quantization, deployment
- `chain_tb`: training, benchmarking
- `chain_tbqeb`: training, benchmarking, quantization, evaluation,
  benchmarking

Only modes exposed by the selected use case are displayed.

## Supported use cases

The UI discovers support from the SQLite catalog and local templates for:

- Arc fault detection
- Audio event detection
- Depth estimation
- Face detection
- Gaze estimation
- Hand posture recognition
- Human activity recognition
- Image classification
- Instance segmentation
- Neural style transfer
- Object detection
- Pose estimation
- Re-identification
- Semantic segmentation
- Speech enhancement
- Time-series classification
- Time-series regression

TensorFlow and PyTorch selectors are displayed only where the selected use
case exposes the corresponding framework. 

## Catalog-backed behavior

- Model and checkpoint options are filtered by framework and operation mode.
- Dataset and subset options are filtered by use case and framework.
- Input shapes and model precisions are filtered by compatible model variants.
- Quantizer and operating-mode options are shown only when supported by the
  active configuration.

## Runtime and deployment

- The backend is a Flask/Dash application.
- The production launcher uses Waitress and defaults to
  `127.0.0.1:8050`.
- The application path is `/st-edge-ai-model-configurator/`.
- Python 3.13 is the repository-supported runtime.
- The packaged runtime catalog is
  `common/catalog/modelzoo_catalog.sqlite`.

## Known limitations

### YAML import and export

- Unknown custom fields can be reported and preserved in custom-import mode,
  but they may not have dedicated form controls.
- Model and dataset selectors are limited to catalog entries; custom values are not available in the menus.


### Local desktop integration

- Native Browse buttons operate on the backend host filesystem. The browser
  and backend are expected to run on the same machine.
- Native file/folder dialogs require a graphical desktop session and are not
  available in a headless server environment.
- Paths are not uploaded by the browser; they must be accessible to the backend
  process.

### Execution and results

- On-target validation and prediction are not supported.
- Launching requires the dependencies, datasets, tools to be installed and accessible.
- ST Edge AI Model Bench execution requires valid credentials at launch time.
- Run metadata and artifacts are stored locally under the configurator run
  directory; moving or deleting that directory removes UI access to those
  results.
- Artifact and metric visualization depends on recognizable output files being
  produced by the underlying service.
- Stopping a run is process-based and cannot guarantee cleanup performed only
  by a graceful workflow shutdown.

### Service exposure

- The application does not provide a built-in multi-user authentication or
  authorization layer. It is intended for local use or deployment behind a
  trusted, authenticated network boundary.
- Native path selection and local experiment execution make the backend
  unsuitable for direct exposure to untrusted clients.