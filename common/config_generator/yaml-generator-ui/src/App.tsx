/*---------------------------------------------------------------------------------------------
 * Copyright (c) 2026 STMicroelectronics.
 * All rights reserved.
 * This software is licensed under terms that can be found in the LICENSE file in
 * the root directory of this software component.
 * If no LICENSE file comes with this software, it is provided AS-IS.
 *--------------------------------------------------------------------------------------------*/

import {
  Button,
  Card,
  Field,
  Input,
  Select,
  Switch,
  Tabs,
  Text,
  Textarea,
} from "@prj-daisy/design-system-react";
import {
  RiAddLine,
  RiArrowLeftLine,
  RiArrowDownLine,
  RiArrowRightLine,
  RiArrowUpLine,
  RiCloseLine,
  RiDeleteBinLine,
  RiDownload2Line,
  RiDownloadCloud2Line,
  RiEditLine,
  RiErrorWarningLine,
  RiExternalLinkLine,
  RiFileAddLine,
  RiFileCheckLine,
  RiFileCopyLine,
  RiFileTextLine,
  RiFolderOpenLine,
  RiPlayCircleLine,
  RiRefreshLine,
  RiSaveLine,
  RiSearchLine,
  RiSettings3Line,
  RiStopFill,
  RiArrowLeftRightLine,
  RiTimerLine,
  RiUpload2Line,
} from "@remixicon/react";
import {
  startTransition,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type ComponentType,
  type DragEvent,
  type ReactElement,
  type ReactNode,
} from "react";
import modelFactoryLogo from "./assets/MF.png";
import mlflowLogo from "./assets/mlflow.png";
import pytorchLogo from "./assets/pytorch-logo.png";
import tensorflowLogo from "./assets/Tensorflow_logo.svg.webp";

type Option = {
  label: string;
  value: string;
};

type DeveloperCloudCredentials = {
  password: string;
  username: string;
};

type FieldNode = {
  control: "boolean" | "number" | "select" | "text" | "textarea";
  depth: number;
  fieldPath: string;
  help: string;
  kind: string;
  label: string;
  max?: number;
  min?: number;
  options: Option[];
  path: string;
  required: boolean;
  step?: number;
  type: "field";
  value: boolean | number | string;
};

type SectionNode = {
  children: FormNode[];
  depth: number;
  help: string;
  label: string;
  path: string;
  type: "section";
};

type FormNode = FieldNode | SectionNode;

function syncQuantizationOperatingModeField(
  nodes: FormNode[],
  quantizer: FormValue,
): FormNode[] {
  const isOnnxQuantizer = String(quantizer).trim().toLowerCase() === "onnx_quantizer";

  return nodes.map((node) => {
    if (node.type !== "section") {
      return node;
    }

    if (node.path !== "quantization") {
      return {
        ...node,
        children: syncQuantizationOperatingModeField(node.children, quantizer),
      };
    }

    const children = node.children.filter(
      (child) => child.path !== "quantization.operating_mode",
    );
    if (!isOnnxQuantizer) {
      return { ...node, children };
    }
    return node;
  });
}

function filterFormNodes(nodes: FormNode[], query: string): FormNode[] {
  const normalizedQuery = query.trim().toLowerCase();
  if (!normalizedQuery) {
    return nodes;
  }

  return nodes.reduce<FormNode[]>((matchingNodes, node) => {
    const nodeMatches = `${node.label} ${node.path}`
      .toLowerCase()
      .includes(normalizedQuery);
    if (node.type === "field") {
      if (nodeMatches) {
        matchingNodes.push(node);
      }
      return matchingNodes;
    }
    if (nodeMatches) {
      matchingNodes.push(node);
      return matchingNodes;
    }

    const matchingChildren = filterFormNodes(node.children, normalizedQuery);
    if (matchingChildren.length) {
      matchingNodes.push({ ...node, children: matchingChildren });
    }
    return matchingNodes;
  }, []);
}

type FormPayload = {
  augmentationOptions: Option[];
  customConfiguration: boolean;
  filenameSuggestion: string;
  framework: string;
  frameworks: Option[];
  importedConfig?: Record<string, unknown>;
  importReport?: ImportReport;
  loadedFilename: string;
  operationMode: string;
  operationModes: Option[];
  sections: FormNode[];
  useCase: string;
  useCases: Option[];
  validationErrors?: string[];
};

type ImportConflict = {
  actualType: string;
  expectedType: string;
  path: string;
};

type ImportReport = {
  changedPaths: string[];
  conflicts: ImportConflict[];
  unknownPaths: string[];
  unknownSections?: string[];
};

type RawYamlPayload = {
  loadedFilename: string;
  rawYamlText: string;
  validationErrors: string[];
};

type SelectionState = {
  framework?: string;
  operationMode?: string;
  useCase?: string;
};

type FormValue = boolean | number | string;

const FIELD_RESET_DEFAULTS: Record<string, FormValue> = {
  "quantization.onnx_quant_parameters.weightType": "Int8",
  "quantization.onnx_quant_parameters.activType": "Int8",
  "quantization.onnx_quant_parameters.ChannelZeroingThreshold": 1e-7,
  "quantization.iterative_quant_parameters.accuracy_tolerance": 0.3,
  "quantization.iterative_quant_parameters.inspection_split": 1.0,
  "quantization.onnx_quant_parameters.op_types_to_quantize": "[]",
  "quantization.onnx_quant_parameters.nodes_to_quantize": "[]",
  "quantization.onnx_quant_parameters.nodes_to_exclude": "[]",
};

const EMPTY_LIST_FIELD_PATHS = new Set([
  "quantization.onnx_quant_parameters.op_types_to_quantize",
  "quantization.onnx_quant_parameters.nodes_to_quantize",
  "quantization.onnx_quant_parameters.nodes_to_exclude",
]);

type NoticeTone = "error" | "info" | "success";

type NoticeState = {
  text: string;
  tone: NoticeTone;
};

type StepBadgeProps = {
  number: string;
};

type StepActionIconProps = StepBadgeProps & {
  icon: ReactElement;
  size?: number;
};

type RunStep = {
  id: string;
  label: string;
  status: "failed" | "pending" | "running" | "success";
  summary: Record<string, string>;
};

type RunPayload = {
  command?: string[];
  command_text?: string;
  created_at?: string;
  exit_code?: number | null;
  finished_at?: string;
  framework?: string;
  hardware_info?: Record<string, unknown> | null;
  live_snapshot?: Record<string, unknown> | null;
  log?: string;
  metric_series?: RunMetricSeries[];
  pid?: number | null;
  run_id?: string;
  script_path?: string;
  status?: string;
  stop_reason?: string;
  steps?: RunStep[];
  use_case?: string;
  working_directory?: string;
  yaml_path?: string;
  yaml_text?: string;
};

type RunMetric = {
  label: string;
  value: string;
};

type RunMetricPoint = {
  x: number;
  y: number;
};

type RunMetricSeries = {
  label: string;
  points: RunMetricPoint[];
  source: string;
};

type RunArtifact = {
  label: string;
  path: string;
  relativePath: string;
  sizeMb?: number;
  source: string;
  stepId?: string | null;
  type: string;
};

type RunDashboard = {
  label: string;
  path: string;
  type: string;
};

type RunPredictionTable = {
  columns: string[];
  label: string;
  rows: string[][];
  source: string;
};

type RunArtifactsPayload = {
  artifacts: RunArtifact[];
  dashboards: RunDashboard[];
  metrics: RunMetric[];
  predictionTables?: RunPredictionTable[];
  series?: RunMetricSeries[];
  runId: string;
};

type SelectItemComponent = ComponentType<{
  children: ReactNode;
  value: string;
}>;

type TabsTriggerComponent = ComponentType<{
  children: ReactNode;
  value: string;
}>;

type LiveGpuMetric = {
  label?: string;
  memory_percent?: number | null;
  memory_total_mb?: number | null;
  memory_used_mb?: number | null;
  name?: string;
  temperature_c?: number | null;
  util_percent?: number | null;
};

type BrowserFileWritable = {
  close: () => Promise<void>;
  write: (data: Blob) => Promise<void>;
};

type BrowserFileHandle = {
  createWritable: () => Promise<BrowserFileWritable>;
};

type BrowserSaveFilePickerOptions = {
  suggestedName?: string;
  types?: Array<{
    accept: Record<string, string[]>;
    description: string;
  }>;
};

type BrowserWindowWithSavePicker = Window & {
  showSaveFilePicker?: (
    options?: BrowserSaveFilePickerOptions,
  ) => Promise<BrowserFileHandle>;
};

type YamlSaveTarget =
  | { kind: "cancelled" }
  | { kind: "download" }
  | { handle: BrowserFileHandle; kind: "file" };

type YamlSaveResult = "cancelled" | "downloaded" | "saved";

type FormDraft = {
  formValues: Record<string, FormValue>;
  payload: FormPayload;
  savedAt: string;
  version: typeof FORM_DRAFT_VERSION;
};

type EditorSessionDraft = {
  customOperationMode: string | null;
  highlightedYamlLineNumbers: number[];
  highlightedYamlPaths: string[];
  importedFilename: string;
  importUseCase: string;
  isCustomConfiguration: boolean;
  isEditorStarted: boolean;
  isRawYamlDirty: boolean;
  isYamlPreviewOpen: boolean;
  rawYamlText: string | null;
  selection: SelectionState;
  validationErrors: string[];
  version: typeof EDITOR_SESSION_VERSION;
};

type ImportUndoState = {
  customOperationMode: string | null;
  formValues: Record<string, FormValue>;
  importedFilename: string;
  isCustomConfiguration: boolean;
  isEditorStarted: boolean;
  isYamlPreviewOpen: boolean;
  payload: FormPayload | null;
  rawYamlText: string | null;
  referenceAugmentationTechniques: string[];
  referenceFormValues: Record<string, FormValue>;
  selection: SelectionState;
  yamlValidationErrors: string[];
};

const DYNAMIC_REACT_FIELD_PATHS = new Set([
  "dataset.format",
  "dataset.dataset_name",
  "dataset.dataset_subsetname",
  "deployment.hardware_setup.serie",
  "deployment.hardware_setup.board",
  "model.input_shape",
  "model.model_path",
  "model.model_name",
  "model.model_precision",
  "model.pretrained",
  "model.model_type",
  "operation_mode",
  "quantization.operating_mode",
  "quantization.quantizer",
]);

const EMPTY_DATASET_SUBSET_OPTION = "__none__";

const FORM_DRAFT_STORAGE_PREFIX = "stm32ai-yaml-generator:draft";
const FORM_LAST_SELECTION_STORAGE_KEY = "stm32ai-yaml-generator:last-selection";
const FORM_DRAFT_VERSION = 4;
const EDITOR_SESSION_STORAGE_KEY = "stm32ai-yaml-generator:editor-session";
const EDITOR_SESSION_VERSION = 3;

function isSectionNode(node: FormNode): node is SectionNode {
  return node.type === "section";
}

function getLastPathSegment(path: string): string {
  const pathParts = path.split(".");
  return pathParts[pathParts.length - 1] ?? path;
}

type PathPickerKind = "any" | "directory" | "file";

type NativePathPickerResponse = {
  canceled?: boolean;
  path?: string;
};

function isPathPickerField(path: string): boolean {
  const fieldName = getLastPathSegment(path).toLowerCase();
  return fieldName.endsWith("_path")
    || fieldName.endsWith("_file")
    || fieldName.endsWith("_folder")
    || fieldName.endsWith("_dir")
    || fieldName.startsWith("path_to_")
    || ["train_split", "val_split", "test_split"].includes(fieldName);
}

function getPathPickerKind(
  useCase: string | undefined,
  path: string,
  datasetFormat = "",
): PathPickerKind {
  const fieldName = getLastPathSegment(path).toLowerCase();
  if (useCase === "human_activity_recognition" && path.startsWith("dataset.")) {
    return "file";
  }
  if (
    fieldName === "model_path"
    || fieldName.endsWith("_file")
    || fieldName.includes("files_path")
    || ["train_split", "val_split", "test_split"].includes(fieldName)
  ) {
    return "file";
  }
  if (
    useCase === "object_detection"
    && fieldName.endsWith("annotations_path")
    && datasetFormat === "coco"
  ) {
    return "file";
  }
  return "directory";
}

function getAugmentationTechniqueOrder(nodes: FormNode[]): string[] {
  const augmentationSection = nodes.find(
    (node): node is SectionNode =>
      node.type === "section" && node.path === "data_augmentation",
  );

  if (!augmentationSection) {
    return [];
  }

  return augmentationSection.children
    .map((child) => getLastPathSegment(child.path));
}

function extractFieldValues(nodes: FormNode[]): Record<string, FormValue> {
  return nodes.reduce<Record<string, FormValue>>((accumulator, node) => {
    if (node.type === "field") {
      accumulator[node.path] = node.value;
      return accumulator;
    }

    return {
      ...accumulator,
      ...extractFieldValues(node.children),
    };
  }, {});
}

function isFormValueModified(
  path: string,
  values: Record<string, FormValue>,
  referenceValues: Record<string, FormValue>,
): boolean {
  const hasValue = Object.prototype.hasOwnProperty.call(values, path);
  const hasReference = Object.prototype.hasOwnProperty.call(
    referenceValues,
    path,
  );

  return hasValue !== hasReference || (
    hasValue && !Object.is(values[path], referenceValues[path])
  );
}

function countModifiedFields(
  nodes: FormNode[],
  values: Record<string, FormValue>,
  referenceValues: Record<string, FormValue>,
): number {
  return nodes.reduce((count, node) => {
    if (node.type === "field") {
      return count + (
        isFormValueModified(node.path, values, referenceValues) ? 1 : 0
      );
    }

    return count + countModifiedFields(node.children, values, referenceValues);
  }, 0);
}

function countChangedAugmentationTechniques(
  techniques: string[],
  referenceTechniques: string[],
): number {
  const techniqueSet = new Set(techniques);
  const referenceTechniqueSet = new Set(referenceTechniques);

  return techniques.filter((technique) => !referenceTechniqueSet.has(technique)).length
    + referenceTechniques.filter((technique) => !techniqueSet.has(technique)).length;
}

function collectFieldPaths(nodes: FormNode[], paths = new Set<string>()) {
  nodes.forEach((node) => {
    if (node.type === "field") {
      paths.add(node.path);
      return;
    }

    collectFieldPaths(node.children, paths);
  });
  return paths;
}

function filterFormValuesToFieldPaths(
  values: Record<string, FormValue>,
  fieldPaths: Set<string>,
) {
  return Object.fromEntries(
    Object.entries(values).filter(([path]) => fieldPaths.has(path)),
  ) as Record<string, FormValue>;
}

function filterFormValuesForPayload(
  payload: FormPayload,
  values: Record<string, FormValue>,
) {
  return filterFormValuesToFieldPaths(
    values,
    collectFieldPaths(payload.sections),
  );
}

function restoreEmptyListDefaults(
  values: Record<string, FormValue>,
): Record<string, FormValue> {
  const restoredValues = { ...values };
  EMPTY_LIST_FIELD_PATHS.forEach((path) => {
    if (restoredValues[path] === "") {
      restoredValues[path] = "[]";
    }
  });
  return restoredValues;
}

function migrateStoredDefaultValues(
  values: Record<string, FormValue>,
  storedPayload: FormPayload,
  currentPayload: FormPayload,
): Record<string, FormValue> {
  const migratedValues = { ...values };
  const storedDefaults = extractFieldValues(storedPayload.sections);
  const currentDefaults = extractFieldValues(currentPayload.sections);

  Object.entries(currentDefaults).forEach(([path, currentDefault]) => {
    if (
      Object.prototype.hasOwnProperty.call(storedDefaults, path)
      && Object.is(migratedValues[path], storedDefaults[path])
      && !Object.is(storedDefaults[path], currentDefault)
    ) {
      migratedValues[path] = currentDefault;
    }
  });
  return migratedValues;
}

function getChangedFormValuePaths(
  previousValues: Record<string, FormValue>,
  nextValues: Record<string, FormValue>,
): string[] {
  return Object.keys(nextValues).filter(
    (path) =>
      !Object.prototype.hasOwnProperty.call(previousValues, path) ||
      previousValues[path] !== nextValues[path],
  );
}

function getYamlPathLineNumbers(yamlText: string): Map<string, number> {
  const pathLines = new Map<string, number>();
  const parents: Array<{ indent: number; key: string }> = [];

  yamlText.split(/\r?\n/).forEach((line, index) => {
    const match = line.match(/^(\s*)([^#][^:]*?):(?:\s|$)/);
    if (!match) {
      return;
    }

    const indent = match[1].replace(/\t/g, "  ").length;
    const key = match[2].trim().replace(/^(['"])(.*)\1$/, "$2");
    while (parents.length && parents[parents.length - 1].indent >= indent) {
      parents.pop();
    }

    const path = [...parents.map((parent) => parent.key), key].join(".");
    pathLines.set(path, index + 1);
    parents.push({ indent, key });
  });

  return pathLines;
}

function getYamlErrorLineNumbers(
  validationErrors: string[],
  yamlText: string,
): {
  errorLineNumbers: Set<number>;
  sectionLineNumbers: Set<number>;
} {
  const lineNumbers = new Set<number>();
  const unknownSectionStartLines = new Set<number>();
  const pathLines = getYamlPathLineNumbers(yamlText);

  const addFieldLineNumber = (fieldPath: string): boolean => {
    const exactLineNumber = pathLines.get(fieldPath);
    if (exactLineNumber) {
      lineNumbers.add(exactLineNumber);
      return true;
    }

    const nestedEntry = Array.from(pathLines.entries()).find(
      ([path]) => path.endsWith(`.${fieldPath}`),
    );
    if (nestedEntry) {
      lineNumbers.add(nestedEntry[1]);
      return true;
    }
    return false;
  };

  validationErrors.forEach((error) => {
    const explicitLineMatches = Array.from(error.matchAll(/\bline\s+(\d+)\b/gi));
    const problemLineMatch = explicitLineMatches[explicitLineMatches.length - 1];
    if (problemLineMatch) {
      lineNumbers.add(Number(problemLineMatch[1]));
    }

    const datasetSplitPaths: Record<string, string> = {
      prediction: "dataset.prediction_path",
      quantization: "dataset.quantization_path",
      test: "dataset.test_path",
      training: "dataset.training_path",
      validation: "dataset.validation_path",
    };
    const datasetSplitNames = new Set<string>();
    for (const match of error.matchAll(/\bsplit\s+`([^`]+)`/gi)) {
      const splitName = match[1].toLowerCase();
      const splitPath = datasetSplitPaths[splitName];
      if (splitPath) {
        datasetSplitNames.add(splitName);
        addFieldLineNumber(splitPath);
      }
    }

    for (const match of error.matchAll(/Unknown YAML key '([^']+)'/gi)) {
      addFieldLineNumber(match[1]);
    }

    for (const match of error.matchAll(/Unknown attribute\s+[`'"]([^`'"]+)[`'"]/gi)) {
      const attribute = match[1];
      const previousLineNumbers = new Set(lineNumbers);
      if (addFieldLineNumber(attribute)) {
        Array.from(lineNumbers)
          .filter((lineNumber) => !previousLineNumbers.has(lineNumber))
          .forEach((lineNumber) => unknownSectionStartLines.add(lineNumber));
      }
    }

    for (const match of error.matchAll(/`([^`]+)`/g)) {
      if (!datasetSplitNames.has(match[1].toLowerCase())) {
        addFieldLineNumber(match[1]);
      }
    }

    for (const match of error.matchAll(
      /(?:field|key|parameter|value of)\s+['"]([^'"]+)['"]/gi,
    )) {
      addFieldLineNumber(match[1]);
    }

    for (const match of error.matchAll(
      /Path for\s+[`'"]([^`'"]+)[`'"]\s+does not exist/gi,
    )) {
      const executableName = match[1]
        .split(/[\\/]/)
        .pop()
        ?.replace(/\.exe$/i, "")
        .toLowerCase();
      const executablePathAliases: Record<string, string> = {
        stedgeai: "tools.stedgeai.path_to_stedgeai",
        stm32cubeide: "tools.path_to_cubeIDE",
      };
      if (executableName && executablePathAliases[executableName]) {
        addFieldLineNumber(executablePathAliases[executableName]);
      }
    }
  });

  const sectionLineNumbers = new Set<number>();
  const yamlLines = yamlText.split(/\r?\n/);
  unknownSectionStartLines.forEach((startLineNumber) => {
    const sectionHeader = yamlLines[startLineNumber - 1];
    const headerMatch = sectionHeader?.match(/^(\s*)[^#][^:]*?:\s*(?:#.*)?$/);
    if (!headerMatch) {
      return;
    }

    const headerIndent = headerMatch[1].replace(/\t/g, "  ").length;
    const childLineNumbers: number[] = [];
    for (let index = startLineNumber; index < yamlLines.length; index += 1) {
      const line = yamlLines[index];
      if (!line.trim() || line.trimStart().startsWith("#")) {
        childLineNumbers.push(index + 1);
        continue;
      }

      const lineIndent = line.match(/^\s*/)?.[0].replace(/\t/g, "  ").length ?? 0;
      if (lineIndent <= headerIndent) {
        break;
      }
      childLineNumbers.push(index + 1);
    }

    if (childLineNumbers.some((lineNumber) => yamlLines[lineNumber - 1].trim())) {
      sectionLineNumbers.add(startLineNumber);
      childLineNumbers.forEach((lineNumber) => sectionLineNumbers.add(lineNumber));
    }
  });

  return { errorLineNumbers: lineNumbers, sectionLineNumbers };
}

function buildQuery(selection: SelectionState): string {
  const params = new URLSearchParams();
  if (selection.useCase) {
    params.set("use_case", selection.useCase);
  }
  if (selection.framework) {
    params.set("framework", selection.framework);
  }
  if (selection.operationMode) {
    params.set("operation_mode", selection.operationMode);
  }
  const query = params.toString();
  return query ? `?${query}` : "";
}

function renderSelect(
  options: Option[],
  value: string | undefined,
  onValueChange: (nextValue: string) => void,
  placeholder: string,
  size: "small" | "medium" | "large" = "large",
) {
  const optionsKey = options.map((option) => option.value).join("\u001f");
  const selectedValue = value?.trim() || undefined;

  return (
    <Select
      key={`${optionsKey}\u001e${selectedValue ?? "empty"}`}
      placeholder={placeholder}
      render={({ Item }: { Item: SelectItemComponent }) =>
        options.map((option) => (
          <Item key={option.value} value={option.value}>
            {option.label}
          </Item>
        ))
      }
      size={size}
      value={selectedValue}
      onValueChange={onValueChange}
    />
  );
}

function lowercaseOptionLabels(options: Option[]): Option[] {
  return options.map((option) => ({
    ...option,
    label: option.label.toLowerCase(),
  }));
}

function StepBadge({ number }: StepBadgeProps) {
  return <span className="react-step-badge">{number}</span>;
}

function StepActionIcon({ number, icon }: StepActionIconProps) {
  return (
    <span className="react-yaml-step-icon">
      <StepBadge number={number} />
      {icon}
    </span>
  );
}

function getFrameworkLogoLabel(value: string) {
  const normalizedValue = value.trim().toLowerCase();
  if (normalizedValue === "tensorflow") {
    return "TF";
  }
  if (normalizedValue === "pytorch") {
    return "PT";
  }
  return value.slice(0, 2).toUpperCase();
}

function getFrameworkLogoSource(value: string) {
  const normalizedValue = value.trim().toLowerCase();
  if (normalizedValue === "tensorflow") {
    return tensorflowLogo;
  }
  if (normalizedValue === "pytorch") {
    return pytorchLogo;
  }
  return undefined;
}

function renderFrameworkSelector(
  options: Option[],
  value: string | undefined,
  onValueChange: (nextValue: string) => void,
  disabled = false,
) {
  const supportedFrameworks = new Set(
    options.map((option) => option.value.toLowerCase()),
  );
  const visibleOptions = [...options];
  if (!supportedFrameworks.has("tensorflow")) {
    visibleOptions.push({ label: "TensorFlow", value: "tensorflow" });
  }
  if (!supportedFrameworks.has("pytorch")) {
    visibleOptions.push({ label: "PyTorch", value: "pytorch" });
  }

  const orderedOptions = visibleOptions.sort((left, right) => {
    const order = { tensorflow: 0, pytorch: 1 } as Record<string, number>;
    return (order[left.value.toLowerCase()] ?? 2) -
      (order[right.value.toLowerCase()] ?? 2);
  });

  return (
    <div className="react-framework-selector" role="radiogroup">
      {orderedOptions.map((option) => {
        const isSelected = option.value === value;
        const isSupported = supportedFrameworks.has(option.value.toLowerCase());
        const logoSource = getFrameworkLogoSource(option.value);
        return (
          <button
            aria-checked={isSelected}
            className="react-framework-option"
            data-selected={isSelected ? "true" : undefined}
            disabled={disabled || !isSupported}
            key={option.value}
            role="radio"
            title={disabled
              ? "Select a use case first"
              : !isSupported
                ? "Not available for this use case"
                : undefined}
            type="button"
            onClick={() => onValueChange(option.value)}
          >
            <span className="react-framework-radio" aria-hidden="true" />
            {logoSource ? (
              <img
                alt=""
                aria-hidden="true"
                className="react-framework-logo"
                src={logoSource}
              />
            ) : (
              <span
                className="react-framework-logo-fallback"
                aria-hidden="true"
              >
                {getFrameworkLogoLabel(option.value)}
              </span>
            )}
            <span>{option.label}</span>
          </button>
        );
      })}
    </div>
  );
}

function AugmentationTechniquePicker({
  options,
  placeholder,
  value,
  onValueChange,
}: {
  options: Option[];
  placeholder: string;
  value: string | undefined;
  onValueChange: (nextValue: string) => void;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const pickerRef = useRef<HTMLDivElement | null>(null);
  const selectedOption = options.find((option) => option.value === value);

  useEffect(() => {
    if (!isOpen) {
      return;
    }

    function handlePointerDown(event: PointerEvent) {
      const target = event.target;
      if (!(target instanceof Node)) {
        return;
      }

      if (!pickerRef.current?.contains(target)) {
        setIsOpen(false);
      }
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        setIsOpen(false);
      }
    }

    document.addEventListener("pointerdown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);

    return () => {
      document.removeEventListener("pointerdown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [isOpen]);

  return (
    <div className="react-augmentation-select" ref={pickerRef}>
      <button
        aria-expanded={isOpen}
        aria-haspopup="listbox"
        className="react-augmentation-select-trigger"
        type="button"
        onClick={() => setIsOpen((currentValue) => !currentValue)}
      >
        <span>{selectedOption?.label || placeholder}</span>
        <span aria-hidden="true" className="react-augmentation-select-chevron">
          v
        </span>
      </button>
      {isOpen ? (
        <div className="react-augmentation-select-list" role="listbox">
          {options.length ? options.map((option) => (
            <button
              aria-selected={option.value === value}
              className="react-augmentation-select-option"
              key={option.value}
              role="option"
              type="button"
              onClick={() => {
                onValueChange(option.value);
                setIsOpen(false);
              }}
            >
              {option.label}
            </button>
          )) : (
            <div className="react-augmentation-select-empty">
              No techniques available
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}

async function parseJsonResponse<T>(response: Response): Promise<T> {
  const responseText = await response.text();

  if (!responseText.trim()) {
    if (!response.ok) {
      throw new Error(
        response.status >= 500
          ? `The YAML generator backend returned HTTP ${response.status} with an empty response. Check the Python backend log; with dev-react.sh it is written to .yaml-generator-backend.log at the repository root.`
          : `Request failed with status ${response.status}.`,
      );
    }

    throw new Error("The backend returned an empty response.");
  }

  let data: T;

  try {
    data = JSON.parse(responseText) as T;
  } catch {
    const responsePreview = responseText
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 180);
    const contentType = response.headers.get("content-type") || "unknown content-type";
    const responseUrl = response.url || "requested API endpoint";

    throw new Error(
      response.status >= 500
        ? `The YAML generator backend returned HTTP ${response.status} from ${responseUrl} (${contentType}). Check the Python backend log; with dev-react.sh it is written to .yaml-generator-backend.log at the repository root. Response starts with: ${responsePreview || "empty body"}`
        : `The backend returned an invalid JSON response from ${responseUrl} (${response.status}, ${contentType}). Response starts with: ${responsePreview || "empty body"}`,
    );
  }

  if (!response.ok) {
    const errorPayload = data as { details?: string[]; error?: string };
    const detailText = errorPayload.details?.length
      ? ` ${errorPayload.details.join(" ")}`
      : "";
    throw new Error(
      `${errorPayload.error || "Request failed."}${detailText}`.trim(),
    );
  }
  return data;
}

async function parseOptionalJsonResponse<T>(
  response: Response,
  fallbackMessage: string,
): Promise<T> {
  const responseText = await response.text();

  if (!responseText.trim()) {
    throw new Error(fallbackMessage);
  }

  try {
    return JSON.parse(responseText) as T;
  } catch {
    throw new Error(fallbackMessage);
  }
}

function getRequestErrorMessage(error: unknown, fallback: string): string {
  if (error instanceof TypeError) {
    return "Unable to reach the YAML generator backend through /api. Start or restart the Python server, then open the Local URL printed by Python. If using Vite, set VITE_YAML_GENERATOR_BACKEND_URL to the same backend URL.";
  }

  return error instanceof Error ? error.message : fallback;
}

function extractRunIdFromPathname(pathname: string): string | null {
  const match = pathname.match(
    /^\/(?:[^/]+\/)?runs\/([^/]+)$/,
  );
  return match?.[1] ?? null;
}

function buildCanonicalRunPath(runId: string): string {
  return `/st-edge-ai-model-configurator/runs/${encodeURIComponent(runId)}`;
}

function extractRunIdFromUrl(runUrl: string): string | null {
  try {
    return extractRunIdFromPathname(
      new URL(runUrl, window.location.origin).pathname,
    );
  } catch {
    return null;
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function isFormValue(value: unknown): value is FormValue {
  return ["boolean", "number", "string"].includes(typeof value);
}

function getFormSelectionKey(selection: SelectionState): string | null {
  if (!selection.useCase || !selection.framework || !selection.operationMode) {
    return null;
  }

  return [selection.useCase, selection.framework, selection.operationMode]
    .map((value) => encodeURIComponent(value))
    .join("__");
}

function getPayloadSelection(payload: FormPayload): SelectionState {
  return {
    framework: payload.framework,
    operationMode: payload.operationMode,
    useCase: payload.useCase,
  };
}

function getSupportedOperationModes(payload: FormPayload): Option[] {
  if (payload.useCase !== "arc_fault_detection") {
    return payload.operationModes;
  }

  return payload.operationModes.filter(
    (option) => option.value !== "chain_tqeb",
  );
}

function getFormDraftStorageKey(selection: SelectionState): string | null {
  const selectionKey = getFormSelectionKey(selection);
  return selectionKey ? `${FORM_DRAFT_STORAGE_PREFIX}:${selectionKey}` : null;
}

function readStoredJson(key: string): unknown {
  try {
    const rawValue = window.localStorage.getItem(key);
    return rawValue ? JSON.parse(rawValue) : null;
  } catch {
    return null;
  }
}

function readLastFormSelection(): SelectionState | null {
  const storedValue = readStoredJson(FORM_LAST_SELECTION_STORAGE_KEY);
  if (!isRecord(storedValue)) {
    return null;
  }

  return {
    framework: typeof storedValue.framework === "string" ? storedValue.framework : undefined,
    operationMode: typeof storedValue.operationMode === "string" ? storedValue.operationMode : undefined,
    useCase: typeof storedValue.useCase === "string" ? storedValue.useCase : undefined,
  };
}

function writeLastFormSelection(selection: SelectionState) {
  const storageKey = getFormSelectionKey(selection);
  if (!storageKey) {
    return;
  }

  try {
    window.localStorage.setItem(FORM_LAST_SELECTION_STORAGE_KEY, JSON.stringify(selection));
  } catch {
    // Browsers can disable local storage; the editor still works without drafts.
  }
}

function readFormDraft(selection: SelectionState): FormDraft | null {
  const storageKey = getFormDraftStorageKey(selection);
  if (!storageKey) {
    return null;
  }

  const storedValue = readStoredJson(storageKey);
  if (!isRecord(storedValue) || !isRecord(storedValue.payload) || !isRecord(storedValue.formValues)) {
    return null;
  }

  if (storedValue.version !== FORM_DRAFT_VERSION) {
    clearFormDraft(selection);
    return null;
  }

  const formValues = Object.entries(storedValue.formValues).reduce<Record<string, FormValue>>(
    (values, [key, value]) => {
      if (isFormValue(value)) {
        values[key] = value;
      }
      return values;
    },
    {},
  );

  return {
    formValues,
    payload: storedValue.payload as FormPayload,
    savedAt: typeof storedValue.savedAt === "string" ? storedValue.savedAt : "",
    version: FORM_DRAFT_VERSION,
  };
}

function writeFormDraft(payload: FormPayload, formValues: Record<string, FormValue>) {
  const selection = getPayloadSelection(payload);
  const storageKey = getFormDraftStorageKey(selection);
  if (!storageKey) {
    return;
  }

  const draft: FormDraft = {
    formValues,
    payload,
    savedAt: new Date().toISOString(),
    version: FORM_DRAFT_VERSION,
  };

  try {
    window.localStorage.setItem(storageKey, JSON.stringify(draft));
    writeLastFormSelection(selection);
  } catch {
    // Keep form editing functional even when local storage quota is exceeded.
  }
}

function clearFormDraft(selection: SelectionState) {
  const storageKey = getFormDraftStorageKey(selection);
  if (!storageKey) {
    return;
  }

  try {
    window.localStorage.removeItem(storageKey);
  } catch {
    // Ignore storage failures; the next backend refresh still restores defaults.
  }
}

function readEditorSessionDraft(): EditorSessionDraft | null {
  const storedValue = readStoredJson(EDITOR_SESSION_STORAGE_KEY);
  if (!isRecord(storedValue) || storedValue.version !== EDITOR_SESSION_VERSION) {
    return null;
  }

  const selection = isRecord(storedValue.selection)
    ? {
        framework: typeof storedValue.selection.framework === "string"
          ? storedValue.selection.framework
          : undefined,
        operationMode: typeof storedValue.selection.operationMode === "string"
          ? storedValue.selection.operationMode
          : undefined,
        useCase: typeof storedValue.selection.useCase === "string"
          ? storedValue.selection.useCase
          : undefined,
      }
    : {};

  return {
    customOperationMode: typeof storedValue.customOperationMode === "string"
      ? storedValue.customOperationMode
      : null,
    highlightedYamlLineNumbers: Array.isArray(storedValue.highlightedYamlLineNumbers)
      ? storedValue.highlightedYamlLineNumbers.filter(
          (lineNumber): lineNumber is number => Number.isInteger(lineNumber) && lineNumber > 0,
        )
      : [],
    highlightedYamlPaths: Array.isArray(storedValue.highlightedYamlPaths)
      ? storedValue.highlightedYamlPaths.filter(
          (path): path is string => typeof path === "string",
        )
      : [],
    importedFilename: typeof storedValue.importedFilename === "string"
      ? storedValue.importedFilename
      : "",
    importUseCase: typeof storedValue.importUseCase === "string"
      ? storedValue.importUseCase
      : "",
    isCustomConfiguration: storedValue.isCustomConfiguration === true,
    isEditorStarted: storedValue.isEditorStarted === true,
    isRawYamlDirty: storedValue.isRawYamlDirty === true,
    isYamlPreviewOpen: storedValue.isYamlPreviewOpen !== false,
    rawYamlText: typeof storedValue.rawYamlText === "string"
      ? storedValue.rawYamlText
      : null,
    selection,
    validationErrors: Array.isArray(storedValue.validationErrors)
      ? storedValue.validationErrors.filter(
          (error): error is string => typeof error === "string",
        )
      : [],
    version: EDITOR_SESSION_VERSION,
  };
}

function writeEditorSessionDraft(draft: EditorSessionDraft): boolean {
  try {
    window.localStorage.setItem(
      EDITOR_SESSION_STORAGE_KEY,
      JSON.stringify(draft),
    );
    return true;
  } catch {
    // Keep editing functional when local storage is unavailable or full.
    return false;
  }
}

function summarizePath(value: unknown): string {
  if (typeof value !== "string" || !value.trim()) {
    return "Unknown";
  }

  const pathParts = value.split(/[\\/]/).filter(Boolean);
  if (pathParts.length < 2) {
    return value;
  }

  return `${pathParts[pathParts.length - 2]}/${pathParts[pathParts.length - 1]}`;
}

function getDownloadFilename(value: unknown, fallback: string): string {
  if (typeof value !== "string" || !value.trim()) {
    return fallback;
  }

  const filename = value.split(/[\\/]/).filter(Boolean).pop();
  return filename || fallback;
}

function downloadYamlFile(yamlText: string, filename: string) {
  const downloadUrl = URL.createObjectURL(
    new Blob([yamlText], { type: "application/x-yaml;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = downloadUrl;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(downloadUrl);
}

async function requestYamlSaveTarget(filename: string): Promise<YamlSaveTarget> {
  const saveFilePicker = (window as BrowserWindowWithSavePicker).showSaveFilePicker;
  if (typeof saveFilePicker !== "function") {
    return { kind: "download" };
  }

  try {
    const handle = await saveFilePicker.call(window, {
      suggestedName: filename,
      types: [
        {
          accept: {
            "application/x-yaml": [".yaml", ".yml"],
            "text/yaml": [".yaml", ".yml"],
          },
          description: "YAML configuration",
        },
      ],
    });
    return { handle, kind: "file" };
  } catch (error) {
    if (error instanceof DOMException && error.name === "AbortError") {
      return { kind: "cancelled" };
    }

    throw error;
  }
}

async function writeYamlToSaveTarget(
  saveTarget: YamlSaveTarget,
  yamlText: string,
  filename: string,
): Promise<YamlSaveResult> {
  if (saveTarget.kind === "cancelled") {
    return "cancelled";
  }

  if (saveTarget.kind === "download") {
    downloadYamlFile(yamlText, filename);
    return "downloaded";
  }

  const writable = await saveTarget.handle.createWritable();
  await writable.write(new Blob([yamlText], { type: "application/x-yaml;charset=utf-8" }));
  await writable.close();
  return "saved";
}

async function saveYamlFile(yamlText: string, filename: string): Promise<YamlSaveResult> {
  const saveTarget = await requestYamlSaveTarget(filename);
  return writeYamlToSaveTarget(saveTarget, yamlText, filename);
}

function extractDatasetPathFromYaml(yamlText: unknown): string {
  if (typeof yamlText !== "string" || !yamlText.trim()) {
    return "Unknown";
  }

  const datasetPathKeys = [
    "training_path",
    "validation_path",
    "test_path",
    "training_audio_path",
    "validation_audio_path",
    "test_audio_path",
    "training_csv_path",
    "validation_csv_path",
    "test_csv_path",
    "quantization_audio_path",
    "quantization_csv_path",
    "prediction_audio_path",
    "audio_path",
    "audio_csv_path",
  ];

  for (const line of yamlText.split(/\r?\n/)) {
    const match = line.match(/^\s*([a-zA-Z0-9_]+)\s*:\s*(.*?)\s*(?:#.*)?$/);
    if (!match) {
      continue;
    }

    const [, key, rawValue] = match;
    if (!datasetPathKeys.includes(key)) {
      continue;
    }

    const cleanedValue = rawValue.trim().replace(/^['"]|['"]$/g, "");
    if (cleanedValue) {
      return summarizePath(cleanedValue);
    }
  }

  return "Unknown";
}

function extractModelFromYaml(yamlText: unknown): string {
  if (typeof yamlText !== "string" || !yamlText.trim()) {
    return "Unknown";
  }

  const preferredKeys = ["model_name", "model_type", "model_path"];
  const parsedValues = new Map<string, string>();

  for (const line of yamlText.split(/\r?\n/)) {
    const match = line.match(/^\s*([a-zA-Z0-9_]+)\s*:\s*(.*?)\s*(?:#.*)?$/);
    if (!match) {
      continue;
    }

    const [, key, rawValue] = match;
    if (!preferredKeys.includes(key)) {
      continue;
    }

    const cleanedValue = rawValue.trim().replace(/^['"]|['"]$/g, "");
    if (cleanedValue) {
      parsedValues.set(key, cleanedValue);
    }
  }

  if (parsedValues.has("model_name")) {
    return formatSelectionLabel(parsedValues.get("model_name"));
  }

  if (parsedValues.has("model_type")) {
    return formatSelectionLabel(parsedValues.get("model_type"));
  }

  if (parsedValues.has("model_path")) {
    return summarizePath(parsedValues.get("model_path"));
  }

  return "Unknown";
}

function extractRawOperationModeFromYaml(yamlText: unknown): string {
  if (typeof yamlText !== "string" || !yamlText.trim()) {
    return "";
  }

  for (const line of yamlText.split(/\r?\n/)) {
    const match = line.match(/^\s*operation_mode\s*:\s*(.*?)\s*(?:#.*)?$/);
    if (!match) {
      continue;
    }

    const cleanedValue = match[1].trim().replace(/^['"]|['"]$/g, "");
    if (cleanedValue) {
      return cleanedValue;
    }
  }

  return "";
}

function upsertOperationModeInYaml(
  yamlText: string,
  operationMode: string,
): string {
  const operationModeLine = `operation_mode: ${operationMode}`;
  const existingLinePattern = /^\s*operation_mode\s*:.*$/m;
  if (existingLinePattern.test(yamlText)) {
    return yamlText.replace(existingLinePattern, operationModeLine);
  }
  return `${operationModeLine}\n${yamlText}`;
}

function getFirstChangedYamlLineNumber(
  previousYamlText: string,
  nextYamlText: string,
): number {
  const previousLines = previousYamlText.split(/\r?\n/);
  const nextLines = nextYamlText.split(/\r?\n/);
  const comparableLineCount = Math.max(previousLines.length, nextLines.length);
  for (let index = 0; index < comparableLineCount; index += 1) {
    if (previousLines[index] !== nextLines[index]) {
      return index + 1;
    }
  }
  return 1;
}

function extractOperationModeFromYaml(yamlText: unknown): string {
  const operationMode = extractRawOperationModeFromYaml(yamlText);
  return operationMode ? formatSelectionLabel(operationMode) : "Unknown";
}

function extractFrameworkFromYaml(yamlText: unknown): string {
  if (typeof yamlText !== "string" || !yamlText.trim()) {
    return "Unknown";
  }

  for (const line of yamlText.split(/\r?\n/)) {
    const match = line.match(/^\s*framework\s*:\s*(.*?)\s*(?:#.*)?$/);
    if (!match) {
      continue;
    }

    const framework = match[1].trim().replace(/^['"]|['"]$/g, "");
    if (framework.toLowerCase() === "torch") {
      return "PyTorch";
    }
    if (framework) {
      return formatSelectionLabel(framework);
    }
  }

  return "TensorFlow";
}

function resolveRunFramework(framework: unknown, yamlText: unknown): string {
  if (typeof framework === "string" && framework.trim()) {
    const normalizedFramework = framework.trim().toLowerCase();
    if (normalizedFramework === "pytorch" || normalizedFramework === "torch") {
      return "PyTorch";
    }
    if (normalizedFramework === "tensorflow" || normalizedFramework === "tf") {
      return "TensorFlow";
    }
    return formatSelectionLabel(framework);
  }

  return extractFrameworkFromYaml(yamlText);
}

function resolveImportedOperationMode(
  yamlText: string,
  fallbackOperationMode?: string,
): string | undefined {
  const operationMode = extractRawOperationModeFromYaml(yamlText);
  return operationMode || fallbackOperationMode || undefined;
}

function extractValueFromFormValues(
  values: Record<string, FormValue>,
  preferredSuffixes: string[],
): unknown {
  for (const suffix of preferredSuffixes) {
    const matchingEntry = Object.entries(values).find(([path, value]) => {
      if (!path.endsWith(suffix)) {
        return false;
      }

      if (typeof value === "string") {
        return value.trim().length > 0;
      }

      return value !== null && value !== undefined;
    });

    if (matchingEntry) {
      return matchingEntry[1];
    }
  }

  return undefined;
}

function extractDatasetPathFromFormValues(values: Record<string, FormValue>): string {
  const rawValue = extractValueFromFormValues(values, [
    "training_path",
    "validation_path",
    "test_path",
    "training_audio_path",
    "validation_audio_path",
    "test_audio_path",
    "training_csv_path",
    "validation_csv_path",
    "test_csv_path",
    "quantization_audio_path",
    "quantization_csv_path",
    "prediction_audio_path",
    "audio_path",
    "audio_csv_path",
  ]);

  return typeof rawValue === "string" && rawValue.trim()
    ? summarizePath(rawValue)
    : "Unknown";
}

function extractModelFromFormValues(values: Record<string, FormValue>): string {
  const rawValue = extractValueFromFormValues(values, [
    "model_name",
    "model_type",
    "model_path",
  ]);

  if (typeof rawValue !== "string" || !rawValue.trim()) {
    return "Unknown";
  }

  return rawValue.includes("/") || rawValue.includes("\\")
    ? summarizePath(rawValue)
    : formatSelectionLabel(rawValue);
}

function formatSelectionLabel(value: unknown): string {
  if (typeof value !== "string" || !value.trim()) {
    return "Not selected";
  }

  return value
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(" ");
}

function formatRunTimestamp(value: unknown): string {
  if (typeof value !== "string" || !value.trim()) {
    return "Unknown";
  }

  const parsedDate = new Date(value);

  if (Number.isNaN(parsedDate.getTime())) {
    return value;
  }

  const year = parsedDate.getUTCFullYear();
  const month = String(parsedDate.getUTCMonth() + 1).padStart(2, "0");
  const day = String(parsedDate.getUTCDate()).padStart(2, "0");
  const hours = String(parsedDate.getUTCHours()).padStart(2, "0");
  const minutes = String(parsedDate.getUTCMinutes()).padStart(2, "0");

  return `${year}-${month}-${day} ${hours}:${minutes} UTC`;
}

function formatRunDuration(startValue: unknown, endValue?: unknown): string {
  if (typeof startValue !== "string" || !startValue.trim()) {
    return "Unknown";
  }

  const startedAt = new Date(startValue);
  if (Number.isNaN(startedAt.getTime())) {
    return "Unknown";
  }
  const endedAt = typeof endValue === "string" && endValue.trim()
    ? new Date(endValue)
    : new Date();
  if (Number.isNaN(endedAt.getTime())) {
    return "Unknown";
  }

  const elapsedSeconds = Math.max(
    0,
    Math.floor((endedAt.getTime() - startedAt.getTime()) / 1000),
  );
  const hours = Math.floor(elapsedSeconds / 3600);
  const minutes = Math.floor((elapsedSeconds % 3600) / 60);
  const seconds = elapsedSeconds % 60;

  if (hours > 0) {
    return `${hours} h ${minutes} min ${seconds} s`;
  }
  if (minutes > 0) {
    return `${minutes} min ${seconds} s`;
  }
  return `${seconds} s`;
}

function formatDisplayValue(value: unknown): string {
  if (value === null || value === undefined || value === "") {
    return "Unknown";
  }

  if (Array.isArray(value)) {
    return value.length ? value.map((item) => formatDisplayValue(item)).join(", ") : "Unknown";
  }

  if (typeof value === "object") {
    return JSON.stringify(value, null, 2);
  }

  return String(value);
}

function getNumericValue(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }

  if (typeof value === "string" && value.trim()) {
    const parsedValue = Number(value);
    if (Number.isFinite(parsedValue)) {
      return parsedValue;
    }
  }

  return null;
}

function clampPercent(value: number | null): number {
  if (value === null) {
    return 0;
  }

  return Math.max(0, Math.min(100, value));
}

function stripNegativeNumberInput(rawValue: string): string {
  return rawValue.replace(/-/g, "");
}

function formatPercent(value: unknown): string {
  const numericValue = getNumericValue(value);
  return numericValue === null ? "N/A" : `${numericValue.toFixed(1)}%`;
}

function getLatestEpochProgress(logText: string): { current: number; total: number; value: number } | null {
  const epochPattern = /\bepochs?\D{0,16}(\d+)\s*\/\s*(\d+)\b|\b(\d+)\s*\/\s*(\d+)\s*epochs?\b/gi;
  let match: RegExpExecArray | null;
  let latestProgress: { current: number; total: number; value: number } | null = null;

  while ((match = epochPattern.exec(logText)) !== null) {
    const current = Number(match[1] || match[3]);
    const total = Number(match[2] || match[4]);
    if (Number.isFinite(current) && Number.isFinite(total) && total > 0) {
      latestProgress = {
        current,
        total,
        value: clampPercent((current / total) * 100),
      };
    }
  }

  return latestProgress;
}

function getLatestLoggedPercent(logText: string): number | null {
  const percentPattern = /\b(\d{1,3}(?:\.\d+)?)\s*%/g;
  let match: RegExpExecArray | null;
  let latestPercent: number | null = null;

  while ((match = percentPattern.exec(logText)) !== null) {
    const value = Number(match[1]);
    if (Number.isFinite(value)) {
      latestPercent = clampPercent(value);
    }
  }

  return latestPercent;
}

function getStepLogProgress(
  logText: string,
  stepId: string,
): { current?: number; total?: number; value: number } | null {
  const startPatterns: Record<string, RegExp> = {
    benchmarking: /(?:starting the model benchmark|waiting for benchmark)/gi,
    benchmarking_quantized: /(?:starting the model benchmark|waiting for benchmark)/gi,
    evaluation: /evaluating (?:the )?(?:float|quantized)(?: [a-z0-9_-]+)* model/gi,
    evaluation_float: /evaluating (?:the )?float(?: [a-z0-9_-]+)* model/gi,
    evaluation_quantized: /evaluating (?:the )?quantized(?: [a-z0-9_-]+)* model/gi,
    quantization: /(?:starting .*quantization|quantizing the model)/gi,
  };
  const startPattern = startPatterns[stepId];
  if (!startPattern) {
    return null;
  }

  let startIndex = -1;
  let startMatch: RegExpExecArray | null;
  while ((startMatch = startPattern.exec(logText)) !== null) {
    startIndex = startMatch.index;
  }
  if (startIndex < 0) {
    return null;
  }

  const stepLog = logText.slice(startIndex);
  const tqdmPercentPattern = /(\d{1,3}(?:\.\d+)?)%\|/g;
  const tqdmCountPattern = /(\d+)\s*\/\s*(\d+)\s*\[/g;
  let latestPercent: number | null = null;
  let latestCount: { current: number; total: number } | null = null;
  let progressMatch: RegExpExecArray | null;

  while ((progressMatch = tqdmPercentPattern.exec(stepLog)) !== null) {
    latestPercent = clampPercent(Number(progressMatch[1]));
  }
  while ((progressMatch = tqdmCountPattern.exec(stepLog)) !== null) {
    const current = Number(progressMatch[1]);
    const total = Number(progressMatch[2]);
    if (Number.isFinite(current) && Number.isFinite(total) && total > 0) {
      latestCount = { current, total };
    }
  }

  if (latestPercent === null && latestCount === null) {
    return null;
  }
  if (latestPercent !== null) {
    return { value: latestPercent };
  }
  const countProgress = latestCount as { current: number; total: number } | null;
  return {
    ...(countProgress || {}),
    value: countProgress
      ? clampPercent((countProgress.current / countProgress.total) * 100)
      : 0,
  };
}

function getExperimentProgress({
  logLineCount,
  logText,
  seriesList,
  status,
  stopReason,
  steps,
}: {
  logLineCount: number;
  logText: string;
  seriesList: RunMetricSeries[];
  status: "failed" | "interrupted" | "running" | "success";
  stopReason?: string;
  steps: RunStep[];
}): { detail: string; label: string; value: number } {
  if (status === "success") {
    return { detail: "Experiment completed successfully.", label: "Complete", value: 100 };
  }

  if (status === "failed") {
    return { detail: "Experiment stopped. Check logs for the failing step.", label: "Stopped", value: 100 };
  }

  if (status === "interrupted") {
    return { detail: stopReason || "Experiment stopped.", label: "Interrupted", value: 100 };
  }

  const epochProgress = getLatestEpochProgress(logText);
  if (steps.length) {
    const completedSteps = steps.filter((step) => step.status === "success").length;
    const currentStep =
      steps.find((step) => step.status === "running") ||
      steps.find((step) => step.status === "pending");
    const stepLogProgress = currentStep?.status === "running"
      ? getStepLogProgress(logText, currentStep.id)
      : null;
    const currentStepProgress = currentStep?.status === "running"
      ? currentStep.id === "training" && epochProgress
        ? epochProgress.value / 100
        : stepLogProgress
          ? stepLogProgress.value / 100
        : 0.35
      : 0;
    const value = Math.min(
      99,
      Math.max(4, ((completedSteps + currentStepProgress) / steps.length) * 100),
    );

    if (currentStep) {
      const stepDetails: Record<string, string> = {
        benchmarking: "Benchmarking the model on the selected STM32 target.",
        benchmarking_quantized: "Benchmarking the quantized model on the selected STM32 target.",
        deployment: "Generating the deployment project and files.",
        evaluation: "Evaluating the model on the configured dataset.",
        evaluation_float: "Evaluating the float model on the configured dataset.",
        evaluation_quantized: "Evaluating the quantized model on the configured dataset.",
        quantization: "Quantizing the trained model.",
        training: epochProgress
          ? `Epoch ${epochProgress.current} of ${epochProgress.total}`
          : "Preparing and training the model.",
      };
      const operationProgressDetail = stepLogProgress
        ? stepLogProgress.current !== undefined && stepLogProgress.total !== undefined
          ? `${stepLogProgress.current} of ${stepLogProgress.total} (${stepLogProgress.value.toFixed(0)}%)`
          : `${stepLogProgress.value.toFixed(0)}% complete`
        : null;
      return {
        detail: currentStep.status === "pending"
          ? `Preparing ${currentStep.label.toLowerCase()}.`
          : operationProgressDetail ||
            stepDetails[currentStep.id] ||
            `Running ${currentStep.label.toLowerCase()}.`,
        label: currentStep.label,
        value,
      };
    }
  }

  if (epochProgress) {
    return {
      detail: `Epoch ${epochProgress.current} of ${epochProgress.total}`,
      label: "Running",
      value: epochProgress.value,
    };
  }

  const loggedPercent = getLatestLoggedPercent(logText);
  if (loggedPercent !== null) {
    return {
      detail: "Progress reported by the experiment logs.",
      label: "Running",
      value: loggedPercent,
    };
  }

  const maxMetricPoints = seriesList.reduce(
    (maxPoints, series) => Math.max(maxPoints, series.points.length),
    0,
  );
  const activityScore = Math.max(logLineCount, maxMetricPoints * 2);
  const value = activityScore ? Math.min(92, 12 + activityScore * 2) : 8;

  return {
    detail: activityScore ? "Live logs and metrics are being collected." : "Waiting for the first live update.",
    label: "Running",
    value,
  };
}

function formatMetricNumber(value: number): string {
  const absoluteValue = Math.abs(value);
  if (absoluteValue >= 100) {
    return value.toFixed(1);
  }
  if (absoluteValue >= 10) {
    return value.toFixed(2);
  }
  if (absoluteValue >= 1) {
    return value.toFixed(3);
  }
  return value.toPrecision(3);
}

function getMetricCurveClassName(label: string): string {
  const normalizedLabel = label.toLowerCase();
  if (normalizedLabel.includes("loss") || normalizedLabel.includes("error")) {
    return "react-run-chart-line react-run-chart-line-loss";
  }
  if (normalizedLabel.includes("val") || normalizedLabel.includes("validation")) {
    return "react-run-chart-line react-run-chart-line-validation";
  }
  return "react-run-chart-line";
}

function normalizeMetricLabel(label: string): string {
  return label.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
}

function getMetricImportance(label: string): number {
  const normalizedLabel = normalizeMetricLabel(label);
  const isValidationMetric = /^(val|validation)_/.test(normalizedLabel);
  const isTaskMetric = /(f1|iou|dice|map|auc)/.test(normalizedLabel);
  const isPrecisionRecallMetric = /(precision|recall)/.test(normalizedLabel);

  if (/^(val|validation)_loss$/.test(normalizedLabel)) {
    return 1;
  }
  if (isValidationMetric && isTaskMetric) {
    return 2;
  }
  if (/^(val|validation)_(accuracy|acc|top_1_accuracy|top_1_acc)$/.test(normalizedLabel)) {
    return 3;
  }
  if (normalizedLabel === "loss" || normalizedLabel === "train_loss") {
    return 4;
  }
  if (!isValidationMetric && isTaskMetric) {
    return 5;
  }
  if (/^(accuracy|acc|train_accuracy|train_acc|top_1_accuracy|top_1_acc)$/.test(normalizedLabel)) {
    return 6;
  }
  if (isValidationMetric && isPrecisionRecallMetric) {
    return 7;
  }
  if (!isValidationMetric && isPrecisionRecallMetric) {
    return 8;
  }

  return Number.POSITIVE_INFINITY;
}

function getImportantMetricSeries(seriesList: RunMetricSeries[]): RunMetricSeries[] {
  const preferredSeries = seriesList
    .map((series, index) => ({
      index,
      priority: getMetricImportance(series.label),
      series,
    }))
    .filter((item) => Number.isFinite(item.priority))
    .sort((left, right) => left.priority - right.priority || left.index - right.index)
    .map((item) => item.series);

  const deduplicatedSeries = new Map<string, RunMetricSeries>();
  for (const series of preferredSeries) {
    const normalizedLabel = normalizeMetricLabel(series.label);
    if (!deduplicatedSeries.has(normalizedLabel)) {
      deduplicatedSeries.set(normalizedLabel, series);
    }
  }

  const importantSeries = Array.from(deduplicatedSeries.values());
  return importantSeries.length ? importantSeries.slice(0, 6) : seriesList.slice(0, 4);
}

function formatGpuMemoryCompact(gpu: LiveGpuMetric): string {
  const usedMemory = getNumericValue(gpu.memory_used_mb);
  const totalMemory = getNumericValue(gpu.memory_total_mb);

  if (usedMemory === null || totalMemory === null) {
    return "VRAM unavailable";
  }

  return `${(usedMemory / 1024).toFixed(1)} / ${(totalMemory / 1024).toFixed(1)} GB VRAM`;
}

function getLiveGpuMetrics(value: unknown): LiveGpuMetric[] {
  if (!Array.isArray(value)) {
    return [];
  }

  return value.filter(isRecord).map((gpu) => ({
    label: typeof gpu.label === "string" ? gpu.label : undefined,
    memory_percent: getNumericValue(gpu.memory_percent),
    memory_total_mb: getNumericValue(gpu.memory_total_mb),
    memory_used_mb: getNumericValue(gpu.memory_used_mb),
    name: typeof gpu.name === "string" ? gpu.name : undefined,
    temperature_c: getNumericValue(gpu.temperature_c),
    util_percent: getNumericValue(gpu.util_percent),
  }));
}

function normalizeRunStatus(status: unknown): "failed" | "interrupted" | "running" | "success" {
  if (status === "interrupted") {
    return status;
  }

  if (status === "success" || status === "failed") {
    return status;
  }

  return "running";
}

function getRunStatusMessage(status: "failed" | "interrupted" | "running" | "success"): string {
  if (status === "success") {
    return "The experiment completed successfully.";
  }

  if (status === "failed") {
    return "The experiment finished with an error. Review the logs and configuration file below.";
  }

  if (status === "interrupted") {
    return "This experiment was stopped because a different YAML configuration was launched.";
  }

  return "The experiment is still running. Logs and hardware details refresh automatically.";
}

function getGpuAccentColor(index: number): string {
  return index % 2 === 0
    ? "var(--run-accent-support)"
    : "var(--run-accent-primary)";
}

function RunSummaryItem({
  featured = false,
  subtle = false,
  label,
  value,
}: {
  featured?: boolean;
  subtle?: boolean;
  label: string;
  value: unknown;
}) {
  return (
    <div
      className="react-run-summary-item"
      data-featured={featured ? "true" : undefined}
      data-subtle={subtle ? "true" : undefined}
    >
      <Text variant="caption" weight="bold">
        {label}
      </Text>
      <Text variant={featured ? "title-h4" : subtle ? "body-s" : "body-m"} weight="medium">
        {formatDisplayValue(value)}
      </Text>
    </div>
  );
}

function RunCodeBlock({
  className,
  children,
  preRef,
  emptyText,
}: {
  className?: string;
  children: ReactNode;
  preRef?: { current: HTMLPreElement | null };
  emptyText: string;
}) {
  return <pre className={`react-run-code-block${className ? ` ${className}` : ""}`} ref={preRef}>{children || emptyText}</pre>;
}

function stripAnsiSequences(value: string): string {
  return value.replace(/\u001b\[[0-9;?]*[ -/]*[@-~]/g, "");
}

function applyBackspaces(value: string): string {
  const characters: string[] = [];

  for (const character of value) {
    if (character === "\b") {
      characters.pop();
      continue;
    }

    characters.push(character);
  }

  return characters.join("");
}

function normalizeConsoleLog(logText: string): string {
  const sanitizedText = stripAnsiSequences(logText).replace(/\r\n/g, "\n");
  const lines = sanitizedText.split("\n");
  const renderedLines: string[] = [];

  for (const rawLine of lines) {
    const carriageSegments = rawLine.split("\r");
    const finalSegment = carriageSegments[carriageSegments.length - 1] ?? "";
    const cleanedLine = applyBackspaces(finalSegment)
      .replace(/[\u0000-\u0008\u000B-\u001F\u007F]/g, "")
      .trimEnd();

    if (!cleanedLine && renderedLines[renderedLines.length - 1] === "") {
      continue;
    }

    renderedLines.push(cleanedLine);
  }

  return renderedLines.join("\n").trim();
}

function getLogLineTone(line: string): "error" | "info" | "warning" | null {
  const normalizedLine = line.toLowerCase();

  if (/\b(error|exception|traceback|fatal|failed|failure)\b/.test(normalizedLine)) {
    return "error";
  }

  if (/\b(warn|warning|deprecated|retry)\b/.test(normalizedLine)) {
    return "warning";
  }

  if (/\b(info|launching|loading|starting|completed|success)\b/.test(normalizedLine)) {
    return "info";
  }

  return null;
}

function RunLogViewer({ autoScroll, logText }: { autoScroll: boolean; logText: string }) {
  const cleanedLogText = normalizeConsoleLog(logText);
  const logLines = cleanedLogText ? cleanedLogText.split(/\n/) : [];
  const preRef = useRef<HTMLPreElement | null>(null);

  useEffect(() => {
    const el = preRef.current;
    if (el && autoScroll) {
      el.scrollTop = el.scrollHeight;
    }
  }, [logText, autoScroll]);

  return (
    <RunCodeBlock className="react-run-code-block-logs" preRef={preRef} emptyText="No logs yet.">
      <div className="react-run-log-lines">
        {logLines.map((line, index) => {
          const tone = getLogLineTone(line);
          const lineClassName = tone
            ? `react-run-log-line react-run-log-line-${tone}`
            : "react-run-log-line";

          return (
            <div className={lineClassName} key={`${index}-${line.slice(0, 24)}`}>
              <span className="react-run-log-line-number">{index + 1}</span>
              <span className="react-run-log-line-text">{line || " "}</span>
            </div>
          );
        })}
      </div>
    </RunCodeBlock>
  );
}

function HardwareMeter({
  accentColor,
  label,
  value,
}: {
  accentColor: string;
  label: string;
  value: number | null;
}) {
  return (
    <div className="react-run-hardware-meter">
      <div className="react-run-hardware-meter-row">
        <Text variant="body-s" weight="medium">{label}</Text>
        <Text variant="body-s" weight="bold">{formatPercent(value)}</Text>
      </div>
      <div className="react-run-hardware-meter-track" aria-hidden="true">
        <div
          className="react-run-hardware-meter-indicator"
          style={{ background: accentColor, width: `${clampPercent(value)}%` }}
        />
      </div>
    </div>
  );
}

function RunHardwareLoadCards({
  compact = false,
  hardwareInfo,
  liveGpuMetrics,
  liveSnapshot,
  status = "running",
}: {
  compact?: boolean;
  hardwareInfo: Record<string, unknown>;
  liveGpuMetrics: LiveGpuMetric[];
  liveSnapshot: Record<string, unknown>;
  status?: "failed" | "interrupted" | "running" | "success";
}) {
  const cpuPercent = getNumericValue(liveSnapshot.cpu_percent);
  const ramPercent = getNumericValue(liveSnapshot.ram_percent);
  const cpuDetail = `${formatDisplayValue(liveSnapshot.cpu_cores || hardwareInfo.cpu_cores)} logical cores`;
  const ramDetail = `${formatDisplayValue(liveSnapshot.ram_used)} / ${formatDisplayValue(liveSnapshot.ram_total_live || liveSnapshot.ram_total || hardwareInfo.ram)}`;

  if (compact) {
    return (
      <div className="react-run-hardware-compact-card">
        {liveGpuMetrics.map((gpu: LiveGpuMetric, index: number) => (
          <div key={gpu.label || gpu.name || `hardware-compact-gpu-${index}`}>
            <HardwareMeter
              accentColor={getGpuAccentColor(index)}
              label={gpu.label || `GPU ${index}`}
              value={gpu.util_percent ?? null}
            />
          </div>
        ))}
        <HardwareMeter
          accentColor="var(--run-accent-primary)"
          label="CPU"
          value={cpuPercent}
        />
        {ramPercent !== null || liveSnapshot.ram_total_live || liveSnapshot.ram_total || hardwareInfo.ram ? (
          <HardwareMeter
            accentColor="var(--run-accent-support)"
            label="Memory"
            value={ramPercent}
          />
        ) : null}
        {status === "running" ? (
          <div className="react-run-hardware-compact-meta">
            <span>Live refresh every 1s</span>
            <span>{formatDisplayValue(liveSnapshot.sample_time)}</span>
          </div>
        ) : null}
      </div>
    );
  }

  return (
    <div className="react-run-hardware-stack">
      {liveGpuMetrics.map((gpu: LiveGpuMetric, index: number) => {
        const gpuTemperature = getNumericValue(gpu.temperature_c);

        return (
          <div className="react-run-hardware-card" key={gpu.label || gpu.name || `hardware-gpu-${index}`}>
            <div className="react-run-hardware-card-header">
              <div>
                <Text variant="body-l" weight="bold">
                  {gpu.label || `GPU ${index}`} - {gpu.name || "Unknown GPU"}
                </Text>
                {!compact ? (
                  <Text variant="body-s" weight="medium">
                    {gpuTemperature !== null ? `Temperature ${gpuTemperature.toFixed(0)} C` : "Temperature unavailable"}
                  </Text>
                ) : null}
              </div>
            </div>
            <HardwareMeter
              accentColor={getGpuAccentColor(index)}
              label="GPU usage"
              value={gpu.util_percent ?? null}
            />
            {!compact ? (
              <HardwareMeter
                accentColor="var(--run-accent-warning)"
                label={formatGpuMemoryCompact(gpu)}
                value={gpu.memory_percent ?? null}
              />
            ) : null}
          </div>
        );
      })}

      <div className="react-run-hardware-card">
        <div className="react-run-hardware-card-header">
          <Text variant="body-l" weight="bold">CPU</Text>
          <Text variant="body-s" weight="medium">{cpuDetail}</Text>
        </div>
        <HardwareMeter
          accentColor="var(--run-accent-primary)"
          label="CPU usage"
          value={cpuPercent}
        />
      </div>

      {ramPercent !== null || liveSnapshot.ram_total_live || liveSnapshot.ram_total || hardwareInfo.ram ? (
        <div className="react-run-hardware-card">
          <div className="react-run-hardware-card-header">
            <Text variant="body-l" weight="bold">Memory</Text>
            <Text variant="body-s" weight="medium">{ramDetail}</Text>
          </div>
          <HardwareMeter
            accentColor="var(--run-accent-support)"
            label="RAM usage"
            value={ramPercent}
          />
        </div>
      ) : null}
    </div>
  );
}

function ExperimentProgress({
  detail,
  elapsedTime,
  isStopping,
  label,
  onStop,
  status,
  statusLabel,
  value,
}: {
  detail: string;
  elapsedTime: string;
  isStopping: boolean;
  label: string;
  onStop: () => void;
  status: "failed" | "interrupted" | "running" | "success";
  statusLabel: string;
  value: number;
}) {
  const progressValue = clampPercent(value);

  return (
    <div className="react-run-hero-progress" data-status={status}>
      <div className="react-run-hero-progress-header">
        <div className="react-run-hero-progress-copy">
          <div className="react-run-hero-progress-title-row">
            <span className="react-run-hero-progress-label">Experiment progress</span>
            <span className="react-run-hero-progress-status">STATUS {statusLabel}</span>
          </div>
          <span className="react-run-hero-progress-detail">{label} - {detail}</span>
        </div>
        <span className="react-run-hero-progress-value">{progressValue.toFixed(0)}%</span>
      </div>
      <div className="react-run-hero-progress-controls">
        <div
          aria-label="Experiment tracking"
          aria-valuemax={100}
          aria-valuemin={0}
          aria-valuenow={Math.round(progressValue)}
          className="react-run-hero-progress-track"
          role="progressbar"
        >
          <div
            className="react-run-hero-progress-indicator"
            style={{ width: `${progressValue}%` }}
          />
        </div>
        <span aria-hidden="true" className="react-run-hero-progress-separator" />
        <div className="react-run-elapsed-time">
          <RiTimerLine aria-hidden="true" />
          <div>
            <span className="react-run-elapsed-time-label">Elapsed time</span>
            <span className="react-run-elapsed-time-value">{elapsedTime}</span>
          </div>
        </div>
        {status === "running" ? (
          <>
            <span aria-hidden="true" className="react-run-hero-progress-separator" />
            <Button
              aria-label="Stop experiment"
              className="react-run-stop-action"
              color="business"
              disabled={isStopping}
              icon={<RiStopFill />}
              iconPosition="left"
              loading={isStopping}
              size="small"
              variant="secondary"
              onClick={onStop}
            >
              {isStopping ? "Stopping..." : "Stop experiment"}
            </Button>
          </>
        ) : null}
      </div>
    </div>
  );
}

function RunMetricCurve({ series }: { series: RunMetricSeries }) {
  const width = 460;
  const height = 220;
  const paddingLeft = 48;
  const paddingRight = 14;
  const paddingTop = 14;
  const paddingBottom = 34;
  const tickCount = 4;
  const points = series.points.filter(
    (point) => Number.isFinite(point.x) && Number.isFinite(point.y),
  );
  if (points.length < 2) {
    return null;
  }

  const xValues = points.map((point) => point.x);
  const yValues = points.map((point) => point.y);
  const minX = Math.min(...xValues);
  const maxX = Math.max(...xValues);
  const minY = Math.min(...yValues);
  const maxY = Math.max(...yValues);
  const xAxisMin = minX === maxX ? minX - 0.5 : minX;
  const xAxisMax = minX === maxX ? maxX + 0.5 : maxX;
  const yAxisMin = minY === maxY ? minY - 0.5 : minY;
  const yAxisMax = minY === maxY ? maxY + 0.5 : maxY;
  const xRange = xAxisMax - xAxisMin;
  const yRange = yAxisMax - yAxisMin;
  const plotWidth = width - paddingLeft - paddingRight;
  const plotHeight = height - paddingTop - paddingBottom;
  const xToSvg = (value: number) => paddingLeft + ((value - xAxisMin) / xRange) * plotWidth;
  const yToSvg = (value: number) => height - paddingBottom - ((value - yAxisMin) / yRange) * plotHeight;
  const xTicks = Array.from({ length: tickCount + 1 }, (_, index) =>
    xAxisMin + (xRange * index) / tickCount,
  );
  const yTicks = Array.from({ length: tickCount + 1 }, (_, index) =>
    yAxisMin + (yRange * index) / tickCount,
  );
  const pathPoints = points
    .map((point) => {
      return `${xToSvg(point.x).toFixed(1)},${yToSvg(point.y).toFixed(1)}`;
    })
    .join(" ");
  const latestValue = points[points.length - 1]?.y;

  return (
    <div className="react-run-chart-card">
      <div className="react-run-chart-header">
        <div>
          <Text variant="body-l" weight="bold">{series.label}</Text>
          {series.source !== "live run log" ? (
            <Text className="react-run-output-path" variant="body-s" weight="medium">
              {series.source}
            </Text>
          ) : null}
        </div>
        <Text variant="title-h4">
          {latestValue === undefined ? "N/A" : formatMetricNumber(latestValue)}
        </Text>
      </div>
      <svg
        aria-label={`${series.label} evolution`}
        className="react-run-chart-svg"
        preserveAspectRatio="none"
        viewBox={`0 0 ${width} ${height}`}
      >
        {xTicks.map((tick, index) => {
          const x = xToSvg(tick);
          return (
            <g key={`x-${index}`}>
              <line
                className="react-run-chart-grid-line"
                x1={x}
                x2={x}
                y1={paddingTop}
                y2={height - paddingBottom}
              />
              <line
                className="react-run-chart-axis-tick-mark"
                x1={x}
                x2={x}
                y1={height - paddingBottom}
                y2={height - paddingBottom + 4}
              />
              <text
                className="react-run-chart-axis-tick-label"
                textAnchor="middle"
                x={x}
                y={height - 9}
              >
                {formatMetricNumber(tick)}
              </text>
            </g>
          );
        })}
        {yTicks.map((tick, index) => {
          const y = yToSvg(tick);
          return (
            <g key={`y-${index}`}>
              <line
                className="react-run-chart-grid-line"
                x1={paddingLeft}
                x2={width - paddingRight}
                y1={y}
                y2={y}
              />
              <line
                className="react-run-chart-axis-tick-mark"
                x1={paddingLeft - 4}
                x2={paddingLeft}
                y1={y}
                y2={y}
              />
              <text
                className="react-run-chart-axis-tick-label"
                textAnchor="end"
                x={paddingLeft - 7}
                y={y + 3}
              >
                {formatMetricNumber(tick)}
              </text>
            </g>
          );
        })}
        <line
          className="react-run-chart-axis-line"
          x1={paddingLeft}
          x2={paddingLeft}
          y1={paddingTop}
          y2={height - paddingBottom}
        />
        <line
          className="react-run-chart-axis-line"
          x1={paddingLeft}
          x2={width - paddingRight}
          y1={height - paddingBottom}
          y2={height - paddingBottom}
        />
        <polyline className={getMetricCurveClassName(series.label)} fill="none" points={pathPoints} />
      </svg>
      <div className="react-run-chart-range">
        <span>Training steps: {formatMetricNumber(minX)} - {formatMetricNumber(maxX)}</span>
        <span>{series.label} range: {formatMetricNumber(minY)} - {formatMetricNumber(maxY)}</span>
      </div>
    </div>
  );
}

function buildRunArtifactUrl(runId: string, artifactPath: string): string {
  return `/api/runs/${encodeURIComponent(runId)}/artifact-file?path=${encodeURIComponent(artifactPath)}`;
}

function isImageArtifact(type: string): boolean {
  return type === "image" || type === "confusion-matrix";
}

function formatArtifactSize(sizeMb: number | undefined): string {
  if (sizeMb === undefined) {
    return "";
  }

  return sizeMb < 0.01 ? "< 0.01 MB" : `${sizeMb.toFixed(2)} MB`;
}

function formatLocalFileSize(sizeBytes: number): string {
  if (sizeBytes < 1024) {
    return `${sizeBytes} B`;
  }
  if (sizeBytes < 1024 * 1024) {
    return `${(sizeBytes / 1024).toFixed(1)} KB`;
  }
  return `${(sizeBytes / (1024 * 1024)).toFixed(1)} MB`;
}

function formatLocalFileModified(lastModified: number): string {
  const modifiedAt = new Date(lastModified);
  const date = modifiedAt.toLocaleDateString("en-US", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
  const time = modifiedAt.toLocaleTimeString("en-US", {
    hour: "numeric",
    minute: "2-digit",
  });
  return `Last modified ${date}, ${time}`;
}

function isModelArtifact(artifact: RunArtifact): boolean {
  return ["model", "trained-model", "quantized-model"].includes(artifact.type);
}

function isTrainingCurveArtifact(artifact: RunArtifact): boolean {
  const artifactName = `${artifact.label} ${artifact.relativePath}`.toLowerCase();
  return /(train|training|history|curve|plot|loss|accuracy)/.test(artifactName);
}

const STEP_REPORT_PRIORITY = [
  /accuracy|acc\b|map|f1|iou|dice|precision|recall|auc|score|snr|psnr|ssim/,
  /loss|mae|mse|error/,
  /^inference time$/,
  /^total ram$/,
  /^total flash$/,
  /^maccs$/,
  /runtime|duration|time per epoch|latency/,
  /model parameters|nb params|model size|ram|flash|rom|cycles/,
  /epochs completed|dataset|board|version/,
];

function getConciseStepSummary(summary: Record<string, string>): Array<[string, string]> {
  return Object.entries(summary)
    .filter(([label]) => !/(?:^|\s)(?:path|directory|weights from model file)(?:$|\s)/i.test(label))
    .map((entry, originalIndex) => {
      const normalizedLabel = entry[0].toLowerCase();
      const priorityIndex = STEP_REPORT_PRIORITY.findIndex((pattern) => pattern.test(normalizedLabel));
      return {
        entry,
        originalIndex,
        priority: priorityIndex === -1 ? STEP_REPORT_PRIORITY.length : priorityIndex,
      };
    })
    .sort((left, right) => left.priority - right.priority || left.originalIndex - right.originalIndex)
    .slice(0, 4)
    .map(({ entry }) => entry);
}

function getStepModelOutput(
  step: RunStep,
  artifacts: RunArtifact[],
): { label: string; path: string } | null {
  const expectedArtifactType = step.id === "training"
    ? "trained-model"
    : step.id === "quantization"
      ? "quantized-model"
      : null;
  if (!expectedArtifactType) {
    return null;
  }

  const artifact = artifacts.find((item) =>
    expectedArtifactType === "trained-model"
      ? item.type === "trained-model" || item.type === "model"
      : item.type === expectedArtifactType,
  );
  const summaryPath = step.summary["Output model path"];
  const path = artifact?.path || summaryPath;
  if (!path) {
    return null;
  }

  return {
    label: step.id === "training" ? "Float model path" : "Quantized model path",
    path,
  };
}

function RunResultsPanel({
  runId,
  importantMetricSeries,
  metrics,
  predictionTables,
  artifacts,
  dashboards,
}: {
  runId: string;
  importantMetricSeries: RunMetricSeries[];
  metrics: RunMetric[];
  predictionTables: RunPredictionTable[];
  artifacts: RunArtifact[];
  dashboards: RunDashboard[];
}) {
  const modelArtifacts = artifacts.filter(isModelArtifact);
  const trainedModelArtifacts = modelArtifacts.filter(
    (artifact) => artifact.type === "model" || artifact.type === "trained-model",
  );
  const quantizedModelArtifacts = modelArtifacts.filter(
    (artifact) => artifact.type === "quantized-model",
  );
  const outputArtifacts = artifacts.filter((artifact) => !isModelArtifact(artifact));
  const trainingCurveArtifacts = outputArtifacts.filter(isTrainingCurveArtifact);
  const confusionMatrixArtifacts = outputArtifacts.filter(
    (artifact) => artifact.type === "confusion-matrix",
  );
  const otherArtifacts = outputArtifacts.filter(
    (artifact) =>
      !isTrainingCurveArtifact(artifact) && artifact.type !== "confusion-matrix",
  );
  const hasCurves = importantMetricSeries.length > 0;
  const hasMetrics = metrics.length > 0;
  const hasGeneratedOutputs =
    trainingCurveArtifacts.length > 0 ||
    confusionMatrixArtifacts.length > 0 ||
    otherArtifacts.length > 0 ||
    modelArtifacts.length > 0 ||
    predictionTables.length > 0 ||
    dashboards.length > 0;

  function renderArtifactGroup(
    title: string,
    groupedArtifacts: RunArtifact[],
    fullWidth = false,
  ) {
    if (!groupedArtifacts.length) {
      return null;
    }

    return (
      <section className="react-run-output-container react-run-generated-card">
        <Text className="react-run-generated-title" variant="body-l" weight="bold">
          {title}
        </Text>
        <div
          className={
            fullWidth
              ? "react-run-generated-artifacts react-run-generated-artifacts-full"
              : "react-run-generated-artifacts"
          }
        >
          {groupedArtifacts.map((artifact) => (
            <a
              className="react-run-output-card react-run-output-link"
              href={buildRunArtifactUrl(runId, artifact.path)}
              key={artifact.path}
              rel="noreferrer"
              target="_blank"
            >
              {isImageArtifact(artifact.type) ? (
                <img
                  alt={artifact.label}
                  className="react-run-output-preview"
                  src={buildRunArtifactUrl(runId, artifact.path)}
                />
              ) : null}
              <Text variant="body-m" weight="bold">{artifact.label}</Text>
              <Text className="react-run-output-path" variant="body-s">
                {formatArtifactSize(artifact.sizeMb)}
              </Text>
            </a>
          ))}
        </div>
      </section>
    );
  }

  function renderModelDownloads(title: string, groupedArtifacts: RunArtifact[]) {
    if (!groupedArtifacts.length) {
      return null;
    }

    return (
      <div className="react-run-model-subsection">
        <Text className="react-run-model-subsection-title" variant="body-m" weight="bold">
          {title}
        </Text>
        <div className="react-run-generated-artifacts">
          {groupedArtifacts.map((artifact) => (
            <a
              className="react-run-best-model-box"
              download={artifact.label}
              href={buildRunArtifactUrl(runId, artifact.path)}
              key={artifact.path}
            >
              <RiFileTextLine aria-hidden="true" className="react-run-best-model-file-icon" />
              <div className="react-run-best-model-info">
                <span className="react-run-best-model-name">{artifact.label}</span>
                <span className="react-run-best-model-path">{artifact.relativePath}</span>
                <span className="react-run-best-model-size">{formatArtifactSize(artifact.sizeMb)}</span>
              </div>
              <RiDownload2Line aria-hidden="true" className="react-run-best-model-download-icon" />
            </a>
          ))}
        </div>
      </div>
    );
  }

  return (
    <section className="react-run-output-section">
      {hasCurves ? (
        <div className="react-run-chart-grid react-run-chart-grid-strip">
          {importantMetricSeries.map((metricSeries) => (
            <RunMetricCurve
              key={`${metricSeries.source}-${metricSeries.label}`}
              series={metricSeries}
            />
          ))}
        </div>
      ) : null}

      {!hasCurves && hasMetrics ? (
        <div className="react-run-chart-grid react-run-chart-grid-strip">
          {metrics.map((metric) => (
            <div className="react-run-chart-card react-run-metric-tile" key={`${metric.label}-${metric.value}`}>
              <div className="react-run-chart-header">
                <Text variant="body-l" weight="bold">{metric.label}</Text>
                <Text variant="title-h4">{metric.value}</Text>
              </div>
            </div>
          ))}
        </div>
      ) : null}

      {!hasCurves && !hasMetrics ? (
        <Text variant="body-m" weight="medium">
          No results were discovered for this run yet.
        </Text>
      ) : null}

      <section className="react-run-output-section">
        <Text variant="title-h4">Generated outputs</Text>
        {hasGeneratedOutputs ? (
          <div className="react-run-generated-grid">
            {renderArtifactGroup("Training curves", trainingCurveArtifacts, true)}
            {renderArtifactGroup("Test confusion matrix", confusionMatrixArtifacts)}
            {otherArtifacts.length
              ? renderArtifactGroup("Outputs", otherArtifacts)
              : null}

            {modelArtifacts.length || dashboards.length ? (
              <section className="react-run-output-container react-run-generated-card">
                <Text className="react-run-generated-title" variant="body-l" weight="bold">
                  Model
                </Text>
                <div className="react-run-model-content">
                  <div className="react-run-model-downloads">
                    {renderModelDownloads("Trained model", trainedModelArtifacts)}
                    {renderModelDownloads("Quantized model", quantizedModelArtifacts)}
                  </div>

                  {dashboards.length ? (
                    <div className="react-run-model-subsection react-run-model-tracking">
                      <Text className="react-run-model-subsection-title" variant="body-m" weight="bold">
                        Experiment Tracking
                      </Text>
                      <div className="react-run-dashboard-list">
                        {[...dashboards]
                          .sort((left, right) =>
                            Number(left.type !== "tensorboard") - Number(right.type !== "tensorboard"),
                          )
                          .map((dashboard) => (
                          <div
                            className="react-run-dashboard-box"
                            key={`${dashboard.type}-${dashboard.path}`}
                          >
                            <div className="react-run-dashboard-brand">
                              {dashboard.type === "tensorboard" ? (
                                <img alt="TensorFlow" src={tensorflowLogo} />
                              ) : (
                                <img alt="MLflow" src={mlflowLogo} />
                              )}
                              <Text variant="body-m" weight="bold">
                                {dashboard.label}
                              </Text>
                            </div>
                            <div className="react-run-dashboard-path-row">
                              <Text className="react-run-output-path" variant="body-s">
                                {dashboard.path}
                              </Text>
                              <a
                                aria-label={`Open ${dashboard.label} path`}
                                className="react-run-dashboard-open-action"
                                href={`file://${dashboard.path}`}
                                rel="noreferrer"
                                target="_blank"
                              >
                                <RiExternalLinkLine aria-hidden="true" />
                              </a>
                            </div>
                          </div>
                          ))}
                      </div>
                    </div>
                  ) : null}
                </div>
              </section>
            ) : null}

            {predictionTables.map((table, tableIndex) => (
              <section
                className="react-run-output-container react-run-generated-card"
                key={`${table.label}-${tableIndex}`}
              >
                <Text className="react-run-generated-title" variant="body-l" weight="bold">
                  {table.label}
                </Text>
                <div className="react-run-prediction-table-card">
                  <div className="react-run-prediction-table-scroll">
                    <table className="react-run-prediction-table">
                      <thead>
                        <tr>
                          {table.columns.map((column, columnIndex) => (
                            <th key={`${column}-${columnIndex}`}>{column}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {table.rows.map((row, rowIndex) => (
                          <tr key={rowIndex}>
                            {row.map((cell, cellIndex) => (
                              <td key={cellIndex}>{cell}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </section>
            ))}
          </div>
        ) : (
          <Text className="react-run-output-empty" variant="body-m">
            No generated outputs were found for this run.
          </Text>
        )}
      </section>
    </section>
  );
}

function RunPage({ runId }: { runId: string }) {
  const [runPayload, setRunPayload] = useState<RunPayload | null>(null);
  const [runArtifacts, setRunArtifacts] = useState<RunArtifactsPayload | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [logActionMessage, setLogActionMessage] = useState<string | null>(null);
  const [isLogAutoScrollEnabled, setIsLogAutoScrollEnabled] = useState(true);
  const [isYamlDrawerOpen, setIsYamlDrawerOpen] = useState(false);
  const [yamlActionMessage, setYamlActionMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [refreshNonce, setRefreshNonce] = useState(0);
  const [isStopping, setIsStopping] = useState(false);

  useEffect(() => {
    let isActive = true;
    let timeoutId: number | undefined;

    async function loadRun(showLoadingState: boolean) {
      if (showLoadingState) {
        setIsLoading(true);
      }

      setErrorMessage(null);

      try {
        const refreshToken = Date.now();
        const response = await fetch(`/api/runs/${encodeURIComponent(runId)}?t=${refreshToken}`, {
          cache: "no-store",
          headers: { Accept: "application/json" },
        });
        const nextPayload = await parseJsonResponse<RunPayload>(response);

        if (!isActive) {
          return;
        }

        setRunPayload(nextPayload);
        const nextStatus = normalizeRunStatus(nextPayload.status);
        const liveSeries = nextPayload.metric_series || [];

        try {
          const artifactsResponse = await fetch(`/api/runs/${encodeURIComponent(runId)}/artifacts?t=${refreshToken}`, {
            cache: "no-store",
            headers: { Accept: "application/json" },
          });
          const nextArtifacts = await parseOptionalJsonResponse<RunArtifactsPayload>(
            artifactsResponse,
            "Metrics and outputs are not available yet. Restart the Python backend so the artifacts API route is registered.",
          );
          if (!artifactsResponse.ok) {
            const errorPayload = nextArtifacts as { error?: string };
            throw new Error(errorPayload.error || "Unable to load run outputs.");
          }
          if (isActive) {
            setRunArtifacts({
              ...nextArtifacts,
              series: nextArtifacts.series?.length
                ? nextArtifacts.series
                : liveSeries,
            });
          }
        } catch (artifactsLoadError) {
          if (isActive) {
            if (liveSeries.length) {
              setRunArtifacts({
                artifacts: [],
                dashboards: [],
                metrics: [],
                runId,
                series: liveSeries,
              });
            } else {
              setRunArtifacts(null);
            }
          }
        }

        if (nextStatus === "running") {
          timeoutId = window.setTimeout(() => {
            void loadRun(false);
          }, 1000);
        }
      } catch (error) {
        if (!isActive) {
          return;
        }

        setErrorMessage(getRequestErrorMessage(error, "Unable to load the run status."));
      } finally {
        if (isActive) {
          setIsLoading(false);
        }
      }
    }

    void loadRun(true);

    return () => {
      isActive = false;
      if (timeoutId) {
        window.clearTimeout(timeoutId);
      }
    };
  }, [refreshNonce, runId]);

  const normalizedStatus = normalizeRunStatus(runPayload?.status);
  const hardwareInfo = isRecord(runPayload?.hardware_info)
    ? runPayload.hardware_info
    : {};
  const liveSnapshot = isRecord(runPayload?.live_snapshot)
    ? runPayload.live_snapshot
    : {};
  const liveGpuMetrics = getLiveGpuMetrics(liveSnapshot.gpus);
  const gpuDescriptions = Array.isArray(hardwareInfo.gpu_descriptions)
    ? hardwareInfo.gpu_descriptions.map((gpu: unknown) => String(gpu))
    : Array.isArray(hardwareInfo.gpus)
      ? hardwareInfo.gpus.map((gpu: unknown) => String(gpu))
    : [];
  const useCaseName = typeof runPayload?.use_case === "string" && runPayload.use_case.trim()
    ? runPayload.use_case.replace(/_/g, " ")
    : "STM32AI experiment";
  const statusLabel = normalizedStatus === "success"
    ? "Finished"
    : formatDisplayValue(runPayload?.status || normalizedStatus);
  const heroStartedAt = formatRunTimestamp(runPayload?.created_at);
  const datasetPath = extractDatasetPathFromYaml(runPayload?.yaml_text);
  const modelName = extractModelFromYaml(runPayload?.yaml_text);
  const operationMode = extractOperationModeFromYaml(runPayload?.yaml_text);
  const framework = resolveRunFramework(
    runPayload?.framework,
    runPayload?.yaml_text,
  );
  const frameworkLogo = getFrameworkLogoSource(framework);
  const workingDirectory = summarizePath(runPayload?.working_directory);
  const runDuration = formatRunDuration(
    runPayload?.created_at,
    runPayload?.finished_at,
  );
  const logText = normalizeConsoleLog(
    typeof runPayload?.log === "string" ? runPayload.log : "",
  );
  const logLineCount = logText.trim() ? logText.split(/\r?\n/).length : 0;
  const lastUpdated = typeof liveSnapshot.sample_time === "string" && liveSnapshot.sample_time.trim()
    ? liveSnapshot.sample_time
    : heroStartedAt;
  const availableMetricSeries = runArtifacts?.series?.length
    ? runArtifacts.series
    : runPayload?.metric_series || [];
  const importantMetricSeries = getImportantMetricSeries(availableMetricSeries);
  const runSteps = runPayload?.steps || [];
  const experimentProgress = getExperimentProgress({
    logLineCount,
    logText,
    seriesList: availableMetricSeries,
    status: normalizedStatus,
    stopReason: runPayload?.stop_reason,
    steps: runSteps,
  });

  useEffect(() => {
    if (!isYamlDrawerOpen) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setIsYamlDrawerOpen(false);
      }
    };

    window.addEventListener("keydown", handleKeyDown);

    return () => {
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [isYamlDrawerOpen]);

  async function handleCopyLogs() {
    if (!logText.trim()) {
      setLogActionMessage("No logs available to copy.");
      return;
    }

    try {
      await navigator.clipboard.writeText(logText);
      setLogActionMessage("Logs copied to clipboard.");
    } catch {
      setLogActionMessage("Unable to copy logs from this browser.");
    }
  }

  async function handleCopyYaml() {
    const yamlText = runPayload?.yaml_text || "";
    if (!yamlText.trim()) {
      setYamlActionMessage("No YAML available to copy.");
      return;
    }

    try {
      await navigator.clipboard.writeText(yamlText);
      setYamlActionMessage("YAML copied to clipboard.");
    } catch {
      setYamlActionMessage("Unable to copy YAML from this browser.");
    }
  }

  async function handleDownloadYaml() {
    const yamlText = runPayload?.yaml_text || "";
    if (!yamlText.trim()) {
      setYamlActionMessage("No YAML available to download.");
      return;
    }

    try {
      const filename = getDownloadFilename(runPayload?.yaml_path, "experiment-config.yaml");
      const saveResult = await saveYamlFile(yamlText, filename);
      if (saveResult === "cancelled") {
        return;
      }

      setYamlActionMessage(
        saveResult === "saved"
          ? "YAML saved to the selected location."
          : "YAML downloaded with the browser default location.",
      );
    } catch {
      setYamlActionMessage("Unable to save YAML from this browser.");
    }
  }

  async function handleStopExperiment() {
    if (normalizedStatus !== "running" || isStopping) {
      return;
    }

    setIsStopping(true);
    setErrorMessage(null);

    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/stop`, {
        method: "POST",
        headers: { Accept: "application/json" },
      });
      const stoppedPayload = await parseJsonResponse<RunPayload>(response);
      setRunPayload(stoppedPayload);
      setRefreshNonce((currentValue) => currentValue + 1);
    } catch (error) {
      setErrorMessage(getRequestErrorMessage(error, "Unable to stop the experiment."));
    } finally {
      setIsStopping(false);
    }
  }

  return (
    <main className="react-run-shell">
      <Card className="react-run-brand-header">
        <div className="react-run-brand-lockup">
          <img
            alt="Model Factory"
            className="react-run-brand-logo"
            src={modelFactoryLogo}
          />
          <Text className="react-run-brand-title" variant="title-h3">
            ST Edge AI Model Configurator
          </Text>
        </div>
      </Card>

      <section
        className="react-run-page-layout"
        data-yaml-open={isYamlDrawerOpen ? "true" : undefined}
      >
        <div className="react-run-main-column">
        <Card className="react-run-hero">
        <div className="react-run-actions">
          <Button
            className="react-run-back-action"
            icon={<RiArrowLeftLine />}
            iconPosition="left"
            size="medium"
            variant="secondary"
            onClick={() => {
              if (window.opener && !window.opener.closed) {
                window.opener.focus();
                window.close();
                return;
              }
              window.location.href = "/st-edge-ai-model-configurator/";
            }}
          >
            Back to editor
          </Button>
        </div>

        <div className="react-run-hero-copy">
          <Text className="react-run-hero-title" variant="title-h2">
            {formatSelectionLabel(runPayload?.use_case || useCaseName)}
          </Text>
          <Text className="react-run-hero-description" variant="body-m" weight="medium">
            {getRunStatusMessage(normalizedStatus)}
          </Text>
          <div className="react-run-meta-list">
            <div className="react-run-meta-item">
              <RiFileTextLine aria-hidden="true" className="react-run-meta-icon" />
              <span className="react-run-meta-value">{formatSelectionLabel(runPayload?.use_case || useCaseName)}</span>
            </div>
            <div className="react-run-meta-item">
              {frameworkLogo ? (
                <img
                  alt=""
                  aria-hidden="true"
                  className="react-run-meta-framework-logo"
                  src={frameworkLogo}
                />
              ) : null}
              <span className="react-run-meta-value">{framework}</span>
            </div>
            <div className="react-run-meta-item">
              <RiSettings3Line aria-hidden="true" className="react-run-meta-icon" />
              <span className="react-run-meta-value">{operationMode}</span>
            </div>
            <div className="react-run-meta-item react-run-meta-yaml-item">
              <button
                aria-controls="run-yaml-drawer"
                aria-expanded={isYamlDrawerOpen}
                aria-label="Open experiment configuration"
                className="react-run-meta-yaml-action"
                title="Experiment configuration"
                type="button"
                onClick={() => setIsYamlDrawerOpen(true)}
              >
                <RiFileTextLine aria-hidden="true" />
                <span>Experiment configuration</span>
              </button>
            </div>
          </div>
        </div>

        <ExperimentProgress
          detail={experimentProgress.detail}
          elapsedTime={runDuration}
          isStopping={isStopping}
          label={experimentProgress.label}
          onStop={() => void handleStopExperiment()}
          status={normalizedStatus}
          statusLabel={statusLabel}
          value={experimentProgress.value}
        />
        <div className="react-run-hero-side">
          <RunHardwareLoadCards
            compact
            hardwareInfo={hardwareInfo}
            liveGpuMetrics={liveGpuMetrics}
            liveSnapshot={liveSnapshot}
            status={normalizedStatus}
          />
        </div>
        </Card>

      {errorMessage ? (
        <section className="react-state-panel react-state-panel-error">
          <Text variant="body-l" weight="bold">
            {errorMessage}
          </Text>
        </section>
      ) : null}

      {isLoading && !runPayload ? (
        <section className="react-state-panel">
          <Text variant="body-l" weight="medium">
            Loading run details...
          </Text>
        </section>
      ) : null}

      {runPayload ? (
        <>
          <Card className="react-run-card">
            <div className="react-run-card-content">
              <Tabs className="react-run-tabs" defaultValue="logs">
                <Tabs.Navigation
                  render={({ Trigger }: { Trigger: TabsTriggerComponent }) => (
                    <>
                      <Trigger value="logs">Metrics & Logs</Trigger>
                      <Trigger value="overview">Summary</Trigger>
                    </>
                  )}
                  size="large"
                />

                <Tabs.Content value="overview">
                  <Card className="react-run-panel-card react-run-panel-card-full react-run-panel-card-overview">
                    <div className="react-run-panel-content">
                      <div className="react-run-overview-header">
                        <div className="react-run-overview-heading">
                          <Text className="react-run-overview-eyebrow" variant="caption" weight="bold">
                            Overview
                          </Text>
                          <Text className="react-run-overview-title" variant="title-h4">Run snapshot</Text>
                          <Text variant="body-m" weight="medium">
                            Follow each stage of this experiment and inspect its results.
                          </Text>
                        </div>
                      </div>

                      {runSteps.length ? (
                        <div className="react-run-steps-section">
                          <div className="react-run-step-chapters">
                            {runSteps.map((step) => {
                              const artifacts = runArtifacts?.artifacts || [];
                              const stepImages = artifacts.filter(
                                (artifact) =>
                                  artifact.stepId === step.id && isImageArtifact(artifact.type),
                              );
                              const conciseSummary = getConciseStepSummary(step.summary);
                              const stepModelOutput = getStepModelOutput(step, artifacts);

                              return (
                                <section className="react-run-step-chapter" key={step.id}>
                                  <div className="react-run-step-chapter-header">
                                    <span className="react-run-step-chapter-dot" data-status={step.status} />
                                    <Text variant="title-h5">{step.label}</Text>
                                    <span className="react-run-step-chapter-status">
                                      {formatSelectionLabel(step.status)}
                                    </span>
                                  </div>
                                  <div className="react-run-step-summary">
                                    {step.status === "pending" ? (
                                      <Text className="react-run-output-empty" variant="body-m">
                                        This step has not started yet.
                                      </Text>
                                    ) : conciseSummary.length ? (
                                      <div className="react-run-step-results">
                                        <Text className="react-run-step-section-title" variant="caption" weight="bold">
                                          Key results
                                        </Text>
                                        <div className="react-run-summary-grid react-run-summary-grid-compact">
                                          {conciseSummary.map(([label, value]) => (
                                            <RunSummaryItem key={label} label={label} value={value} />
                                          ))}
                                        </div>
                                      </div>
                                    ) : !stepModelOutput ? (
                                      <Text className="react-run-output-empty" variant="body-m">
                                        {step.status === "running"
                                          ? "This step is currently running."
                                          : "No summary was extracted for this step yet."}
                                      </Text>
                                    ) : null}
                                    {stepModelOutput ? (
                                      <section className="react-run-step-results">
                                        <Text className="react-run-step-section-title" variant="caption" weight="bold">
                                          Model output
                                        </Text>
                                        <RunSummaryItem
                                          label={stepModelOutput.label}
                                          value={stepModelOutput.path}
                                        />
                                      </section>
                                    ) : null}
                                    {stepImages.length ? (
                                      <section className="react-run-step-images">
                                        <Text variant="body-m" weight="bold">Generated images</Text>
                                        <div className="react-run-step-images-grid">
                                          {stepImages.map((artifact) => (
                                            <a
                                              className="react-run-step-image-link"
                                              href={buildRunArtifactUrl(runId, artifact.path)}
                                              key={artifact.path}
                                              rel="noreferrer"
                                              target="_blank"
                                            >
                                              <img
                                                alt={artifact.label}
                                                className="react-run-step-image"
                                                src={buildRunArtifactUrl(runId, artifact.path)}
                                              />
                                              <span>{artifact.label}</span>
                                            </a>
                                          ))}
                                        </div>
                                      </section>
                                    ) : null}
                                  </div>
                                </section>
                              );
                            })}
                          </div>
                        </div>
                      ) : (
                        <div className="react-run-summary-grid react-run-summary-grid-compact react-run-summary-grid-overview">
                          <RunSummaryItem
                            label="Dataset path"
                            value={datasetPath}
                          />
                          <RunSummaryItem
                            label="Working directory"
                            value={workingDirectory}
                          />
                          <RunSummaryItem
                            label="Model"
                            value={modelName}
                          />
                        </div>
                      )}

                    </div>
                  </Card>
                </Tabs.Content>

                <Tabs.Content value="logs">
                  <Card className="react-run-panel-card">
                    <div className="react-run-panel-content">
                      <div className="react-run-results-header">
                        <Text className="react-run-overview-title" variant="title-h4">Run results</Text>
                        <Text className="react-run-results-note" variant="body-s" weight="medium">
                          Live metrics (Updated automatically)
                        </Text>
                      </div>

                      <div className="react-run-curves-log-stack">
                        <RunResultsPanel
                          runId={runId}
                          importantMetricSeries={importantMetricSeries}
                          metrics={runArtifacts?.metrics || []}
                          predictionTables={runArtifacts?.predictionTables || []}
                          artifacts={runArtifacts?.artifacts || []}
                          dashboards={runArtifacts?.dashboards || []}
                        />

                        <div className="react-run-log-column">
                          <div className="react-run-log-header">
                            <div className="react-run-log-heading">
                              <Text variant="title-h4">Logs</Text>
                              {logActionMessage ? (
                                <Text className="react-run-log-feedback" variant="body-s" weight="medium">
                                  {logActionMessage}
                                </Text>
                              ) : null}
                            </div>
                            <div className="react-run-log-actions">
                              <Switch
                                checked={isLogAutoScrollEnabled}
                                className="react-run-autoscroll-toggle"
                                label="Auto-scroll"
                                labelPosition="left"
                                size="small"
                                onCheckedChange={setIsLogAutoScrollEnabled}
                              />
                              <Button
                                color="business"
                                icon={<RiFileCopyLine />}
                                iconPosition="left"
                                size="small"
                                variant="secondary"
                                onClick={() => void handleCopyLogs()}
                              >
                                Copy logs
                              </Button>
                            </div>
                          </div>

                          {logText.trim() ? (
                            <RunLogViewer autoScroll={isLogAutoScrollEnabled} logText={logText} />
                          ) : (
                            <RunCodeBlock className="react-run-code-block-logs" emptyText="No logs yet.">
                              {""}
                            </RunCodeBlock>
                          )}
                        </div>
                      </div>
                    </div>
                  </Card>
                </Tabs.Content>

              </Tabs>
            </div>
          </Card>

        </>
      ) : null}
        </div>

        {isYamlDrawerOpen ? (
          <aside
            aria-labelledby="run-yaml-drawer-title"
            className="react-run-yaml-column"
            id="run-yaml-drawer"
          >
            <div className="react-run-yaml-drawer-header">
              <div className="react-run-yaml-drawer-heading">
                <RiFileTextLine aria-hidden="true" />
                <div>
                  <Text id="run-yaml-drawer-title" variant="title-h4">
                    Experiment configuration
                  </Text>
                  <Text className="react-run-yaml-drawer-description" variant="body-s" weight="medium">
                    YAML file used to launch this experiment.
                  </Text>
                </div>
              </div>
              <button
                aria-label="Close experiment configuration"
                className="react-run-yaml-drawer-close"
                title="Close"
                type="button"
                onClick={() => setIsYamlDrawerOpen(false)}
              >
                <RiCloseLine aria-hidden="true" />
              </button>
            </div>

            <div className="react-run-yaml-card">
              <div className="react-run-yaml-card-header">
                <div className="react-run-yaml-card-heading">
                  <Text variant="title-h5">Experiment YAML</Text>
                  {yamlActionMessage ? (
                    <Text className="react-run-log-feedback" variant="body-s" weight="medium">
                      {yamlActionMessage}
                    </Text>
                  ) : null}
                </div>
                <div className="react-run-yaml-actions">
                  <Button
                    color="business"
                    icon={<RiFileCopyLine />}
                    iconPosition="left"
                    size="small"
                    variant="secondary"
                    onClick={() => void handleCopyYaml()}
                  >
                    Copy YAML
                  </Button>
                  <Button
                    color="business"
                    icon={<RiSaveLine />}
                    iconPosition="left"
                    size="small"
                    variant="secondary"
                    onClick={() => void handleDownloadYaml()}
                  >
                    Download YAML
                  </Button>
                </div>
              </div>

              <div className="react-run-yaml-drawer-content">
                <RunCodeBlock className="react-run-code-block-yaml" emptyText="No YAML available.">
                  {runPayload?.yaml_text}
                </RunCodeBlock>
              </div>
            </div>
          </aside>
        ) : null}
      </section>
    </main>
  );
}

function YamlEditorPage() {
  const restoredEditorSessionRef = useRef<EditorSessionDraft | null>(
    readEditorSessionDraft(),
  );
  const isEditorSessionReadyRef = useRef(false);
  const [payload, setPayload] = useState<FormPayload | null>(null);
  const [selection, setSelection] = useState<SelectionState>({});
  const [formValues, setFormValues] = useState<Record<string, FormValue>>({});
  const [referenceFormValues, setReferenceFormValues] = useState<
    Record<string, FormValue>
  >({});
  const [referenceAugmentationTechniques, setReferenceAugmentationTechniques] =
    useState<string[]>([]);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [activeAction, setActiveAction] = useState<"launch" | "load" | "save" | "validate" | null>(
    null,
  );
  const [isResettingAll, setIsResettingAll] = useState(false);
  const [resettingFieldPath, setResettingFieldPath] = useState<string | null>(null);
  const [notice, setNotice] = useState<NoticeState | null>(null);
  const [selectedAugmentation, setSelectedAugmentation] = useState("");
  const [yamlPreview, setYamlPreview] = useState("");
  const [isYamlPreviewLoading, setIsYamlPreviewLoading] = useState(false);
  const [isYamlPreviewOpen, setIsYamlPreviewOpen] = useState(true);
  const [isEditorStarted, setIsEditorStarted] = useState(false);
  const [isCustomConfiguration, setIsCustomConfiguration] = useState(false);
  const [customOperationMode, setCustomOperationMode] = useState<string | null>(null);
  const [rawYamlText, setRawYamlText] = useState<string | null>(null);
  const [isRawYamlDirty, setIsRawYamlDirty] = useState(false);
  const [isEditorDraftSaved, setIsEditorDraftSaved] = useState<boolean | null>(null);
  const [hasYamlBeenValidated, setHasYamlBeenValidated] = useState(false);
  const [importedFilename, setImportedFilename] = useState("");
  const [yamlValidationErrors, setYamlValidationErrors] = useState<string[]>([]);
  const [importReport, setImportReport] = useState<ImportReport | null>(null);
  const [importUndoState, setImportUndoState] = useState<ImportUndoState | null>(null);
  const [highlightedImportPaths, setHighlightedImportPaths] = useState<string[]>([]);
  const [highlightedYamlPaths, setHighlightedYamlPaths] = useState<string[]>([]);
  const [highlightedYamlLineNumbers, setHighlightedYamlLineNumbers] = useState<number[]>([]);
  const [isYamlDragActive, setIsYamlDragActive] = useState(false);
  const [pendingYamlFile, setPendingYamlFile] = useState<File | null>(null);
  const [replacementYamlFile, setReplacementYamlFile] = useState<File | null>(null);
  const [replacementImportSelection, setReplacementImportSelection] = useState<SelectionState>({});
  const [replacementFrameworks, setReplacementFrameworks] = useState<Option[]>([]);
  const [replacementOperationModes, setReplacementOperationModes] = useState<Option[]>([]);
  const [isReplacementSelectionLoading, setIsReplacementSelectionLoading] = useState(false);
  const [replacementGenerateSelection, setReplacementGenerateSelection] = useState<SelectionState>({});
  const [replacementGeneratePayload, setReplacementGeneratePayload] = useState<FormPayload | null>(null);
  const [isReplacementGenerateLoading, setIsReplacementGenerateLoading] = useState(false);
  const [importUseCase, setImportUseCase] = useState("");
  const [replacementDialogStep, setReplacementDialogStep] = useState<
    "choose" | "configure-generate" | "import-file" | null
  >(null);
  const [replacementChoice, setReplacementChoice] = useState<"generate" | "import">("generate");
  const [isDeveloperCloudDialogOpen, setIsDeveloperCloudDialogOpen] = useState(false);
  const [developerCloudUsername, setDeveloperCloudUsername] = useState("");
  const [developerCloudPassword, setDeveloperCloudPassword] = useState("");
  const [configurationDialogMode, setConfigurationDialogMode] = useState<
    "close" | "new" | "reset" | null
  >(null);
  const [showUseCaseRequiredError, setShowUseCaseRequiredError] = useState(false);
  const [showFrameworkRequiredError, setShowFrameworkRequiredError] = useState(false);
  const [showOperationModeRequiredError, setShowOperationModeRequiredError] = useState(false);
  const [parameterSearch, setParameterSearch] = useState("");
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputPurposeRef = useRef<"initial" | "replace">("initial");
  const yamlGutterRef = useRef<HTMLDivElement | null>(null);
  const yamlHighlightRef = useRef<HTMLDivElement | null>(null);
  const yamlEditorContentRef = useRef<HTMLDivElement | null>(null);
  const rawYamlErrorLineNumbersRef = useRef<Set<number>>(new Set());
  const lastAutoScrolledYamlErrorRef = useRef("");
  const formValuesRef = useRef<Record<string, FormValue>>({});
  const isPathPickerOpenRef = useRef(false);
  const dynamicFormAbortControllerRef = useRef<AbortController | null>(null);
  const pendingYamlHighlightPathsRef = useRef<Set<string>>(new Set());

  useEffect(() => {
    formValuesRef.current = formValues;
  }, [formValues]);

  function applyPayload(
    nextPayload: FormPayload,
    options: {
      persist?: boolean;
      preserveFormValues?: Record<string, FormValue>;
      preserveReference?: boolean;
      preserveSelection?: boolean;
      restoreDraft?: boolean;
    } = {},
  ) {
    const nextSelection = getPayloadSelection(nextPayload);
    const storedDraft = options.restoreDraft === false
      ? null
      : readFormDraft(nextSelection);
    const supportedOperationModes = getSupportedOperationModes(nextPayload);
    const payloadOperationModeIsSupported = supportedOperationModes.some(
      (option) => option.value === nextPayload.operationMode,
    );
    const payloadToApply = {
      ...nextPayload,
      operationMode: payloadOperationModeIsSupported
        ? nextPayload.operationMode
        : supportedOperationModes[0]?.value ?? "",
      operationModes: supportedOperationModes,
    };
    const defaultFormValues = extractFieldValues(payloadToApply.sections);
    const nextAugmentationTechniques = getAugmentationTechniqueOrder(
      payloadToApply.sections,
    );
    const restoredFormValues = storedDraft
      ? filterFormValuesForPayload(payloadToApply, storedDraft.formValues)
      : {};
    const preservedFormValues = options.preserveFormValues
      ? filterFormValuesForPayload(payloadToApply, options.preserveFormValues)
      : {};
    const restoredOrPreservedValues = storedDraft
      ? migrateStoredDefaultValues(
          { ...defaultFormValues, ...restoredFormValues },
          storedDraft.payload,
          nextPayload,
        )
      : { ...defaultFormValues, ...preservedFormValues };
    const nextFormValues = restoreEmptyListDefaults(
      restoredOrPreservedValues,
    );
    const restoredDatasetName = String(
      nextFormValues["dataset.dataset_name"] ?? "",
    ).trim().toLowerCase();
    if (nextPayload.useCase === "object_detection") {
      if (["darknet", "darknet_yolo"].includes(restoredDatasetName)) {
        nextFormValues["dataset.dataset_name"] = "coco";
      } else if (restoredDatasetName === "voc_yolod") {
        nextFormValues["dataset.dataset_name"] = "voc";
      }
    }

    formValuesRef.current = nextFormValues;
    startTransition(() => {
      setPayload(payloadToApply);
      setSelectedAugmentation((currentValue) =>
        payloadToApply.augmentationOptions.some(
          (option) => option.value === currentValue,
        )
          ? currentValue
          : "",
      );
      setFormValues(nextFormValues);
      setReferenceFormValues((currentReferenceValues) =>
        options.preserveReference
          ? currentReferenceValues
          : nextFormValues,
      );
      setReferenceAugmentationTechniques((currentReferenceTechniques) =>
        options.preserveReference
          ? currentReferenceTechniques
          : nextAugmentationTechniques,
      );
      setSelection((currentSelection) => {
        const currentOperationModeIsSupported =
          !currentSelection.operationMode || supportedOperationModes.some(
            (option) => option.value === currentSelection.operationMode,
          );

        if (options.preserveSelection && currentOperationModeIsSupported) {
          return currentSelection;
        }

        return {
          framework: payloadToApply.framework,
          operationMode: payloadToApply.operationMode,
          useCase: payloadToApply.useCase,
        };
      });
    });

    writeLastFormSelection(getPayloadSelection(payloadToApply));
    if (options.persist) {
      writeFormDraft(payloadToApply, nextFormValues);
    }
  }

  async function fetchForm(
    nextSelection: SelectionState,
    options: { preserveSelection?: boolean; restoreDraft?: boolean } = {},
  ) {
    setIsLoading(true);
    setErrorMessage(null);
    setNotice(null);

    try {
      const response = await fetch(`/api/react-form${buildQuery(nextSelection)}`, {
        headers: { Accept: "application/json" },
      });
      const nextPayload = await parseJsonResponse<FormPayload>(response);
      applyPayload(nextPayload, {
        preserveSelection: options.preserveSelection,
        restoreDraft: options.restoreDraft !== false,
      });
    } catch (error) {
      setErrorMessage(getRequestErrorMessage(error, "Unable to load the form."));
    } finally {
      setIsLoading(false);
      setActiveAction(null);
    }
  }

  useEffect(() => {
    const restoredSession = restoredEditorSessionRef.current;
    const restoredSelection = restoredSession?.isEditorStarted
      ? restoredSession.selection
      : null;
    const initialSelection = restoredSelection ?? {};
    setSelection(initialSelection);

    void (async () => {
      await fetchForm(initialSelection, {
        preserveSelection: true,
        restoreDraft: Boolean(restoredSelection?.useCase),
      });
      if (restoredSession) {
        startTransition(() => {
          setCustomOperationMode(restoredSession.customOperationMode);
          setHighlightedYamlLineNumbers(restoredSession.highlightedYamlLineNumbers);
          setHighlightedYamlPaths(restoredSession.highlightedYamlPaths);
          setImportedFilename(restoredSession.importedFilename);
          setImportUseCase(restoredSession.importUseCase);
          setIsCustomConfiguration(restoredSession.isCustomConfiguration);
          setIsEditorStarted(restoredSession.isEditorStarted);
          setIsRawYamlDirty(restoredSession.isRawYamlDirty);
          setIsYamlPreviewOpen(restoredSession.isYamlPreviewOpen);
          setRawYamlText(restoredSession.rawYamlText);
          setYamlValidationErrors(restoredSession.validationErrors);
        });
      }
      isEditorSessionReadyRef.current = true;
    })();
  }, []);

  useEffect(() => {
    if (!isEditorSessionReadyRef.current) {
      return;
    }

    const isSaved = writeEditorSessionDraft({
      customOperationMode,
      highlightedYamlLineNumbers,
      highlightedYamlPaths,
      importedFilename,
      importUseCase,
      isCustomConfiguration,
      isEditorStarted,
      isRawYamlDirty,
      isYamlPreviewOpen,
      rawYamlText,
      selection,
      validationErrors: yamlValidationErrors,
      version: EDITOR_SESSION_VERSION,
    });
    setIsEditorDraftSaved(isSaved);
  }, [
    customOperationMode,
    highlightedYamlLineNumbers,
    highlightedYamlPaths,
    importedFilename,
    importUseCase,
    isCustomConfiguration,
    isEditorStarted,
    isRawYamlDirty,
    isYamlPreviewOpen,
    rawYamlText,
    selection,
    yamlValidationErrors,
  ]);

  useEffect(() => {
    if (!highlightedImportPaths.length) {
      return;
    }

    const timeoutId = window.setTimeout(() => setHighlightedImportPaths([]), 4500);
    return () => window.clearTimeout(timeoutId);
  }, [highlightedImportPaths]);

  useEffect(() => {
    if (!configurationDialogMode) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setConfigurationDialogMode(null);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [configurationDialogMode]);

  useEffect(() => {
    if (!isDeveloperCloudDialogOpen) {
      return;
    }

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setDeveloperCloudUsername("");
        setDeveloperCloudPassword("");
        setIsDeveloperCloudDialogOpen(false);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isDeveloperCloudDialogOpen]);

  useEffect(() => {
    if (!payload) {
      setYamlPreview("");
      return;
    }

    const abortController = new AbortController();
    const timeoutId = window.setTimeout(() => {
      setIsYamlPreviewLoading(true);
      void fetch("/api/react-form/save", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          formValues: filterFormValuesForPayload(payload, formValues),
          framework: payload.framework,
          importedConfig: payload.importedConfig,
          omitOperationMode: isCustomConfiguration && !customOperationMode,
          operationMode: customOperationMode || selection.operationMode,
          preserveImportedConfig: isCustomConfiguration && rawYamlText !== null,
          useCase: payload.useCase,
        }),
        signal: abortController.signal,
      })
        .then((response) =>
          parseJsonResponse<{ filename: string; yamlText: string }>(response),
        )
        .then((data) => {
          setYamlPreview(data.yamlText);
          const generatedHighlightPaths = Array.from(
            pendingYamlHighlightPathsRef.current,
          );
          pendingYamlHighlightPathsRef.current.clear();
          if (generatedHighlightPaths.length) {
            setHighlightedYamlPaths((currentPaths) => Array.from(new Set([
              ...currentPaths,
              ...generatedHighlightPaths,
            ])));
          }
        })
        .catch((error) => {
          if (error instanceof DOMException && error.name === "AbortError") {
            return;
          }
        })
        .finally(() => {
          if (!abortController.signal.aborted) {
            setIsYamlPreviewLoading(false);
          }
        });
    }, 250);

    return () => {
      window.clearTimeout(timeoutId);
      abortController.abort();
    };
  }, [payload, formValues, isCustomConfiguration, customOperationMode, rawYamlText, selection.operationMode]);

  async function refreshDynamicForm(
    changedPath: string,
    nextFormValues: Record<string, FormValue>,
    operationModeOverride?: string,
  ) {
    const currentUseCase = payload?.useCase ?? selection.useCase;
    const currentFramework = payload?.framework ?? selection.framework;
    const currentOperationMode = operationModeOverride ??
      selection.operationMode;

    if (!currentUseCase || !currentFramework || !currentOperationMode) {
      return;
    }

    dynamicFormAbortControllerRef.current?.abort();
    const abortController = new AbortController();
    dynamicFormAbortControllerRef.current = abortController;
    setErrorMessage(null);
    setNotice(null);

    const submittedFormValues = changedPath === "operation_mode"
      ? { operation_mode: nextFormValues.operation_mode }
      : nextFormValues;

    try {
      const response = await fetch("/api/react-form/update", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          changedPath,
          formValues: payload
            ? filterFormValuesForPayload(payload, submittedFormValues)
            : submittedFormValues,
          framework: currentFramework,
          importedConfig: payload?.importedConfig,
          operationMode: currentOperationMode,
          preserveImportedConfig: isCustomConfiguration && rawYamlText !== null,
          useCase: currentUseCase,
          yamlText: rawYamlText,
        }),
        signal: abortController.signal,
      });
      const nextPayload = await parseJsonResponse<FormPayload>(response);
      if (abortController.signal.aborted) {
        return;
      }
      const valuesChangedDuringRefresh = Object.fromEntries(
        Object.entries(formValuesRef.current).filter(
          ([path, value]) => !Object.is(nextFormValues[path], value),
        ),
      ) as Record<string, FormValue>;
      const preserveObjectDetectionValues =
        currentUseCase === "object_detection"
        && currentFramework === "tensorflow";
      const submittedObjectDetectionValues = preserveObjectDetectionValues
        ? { ...submittedFormValues }
        : {};
      if (changedPath === "dataset.dataset_name") {
        delete submittedObjectDetectionValues["dataset.dataset_subsetname"];
      } else if (changedPath === "deployment.hardware_setup.serie") {
        delete submittedObjectDetectionValues[
          "deployment.hardware_setup.board"
        ];
        delete submittedObjectDetectionValues["deployment.c_project_path"];
      } else if (changedPath === "deployment.hardware_setup.board") {
        delete submittedObjectDetectionValues["deployment.c_project_path"];
      } else if (
        changedPath === "dataset.dataset_subsetname"
        && String(
          submittedObjectDetectionValues["dataset.dataset_name"] ?? "",
        ).trim().toLowerCase() === "coco"
      ) {
        delete submittedObjectDetectionValues["dataset.class_names"];
        delete submittedObjectDetectionValues["dataset.classes_file_path"];
        delete submittedObjectDetectionValues.class_names;
        delete submittedObjectDetectionValues.classes_file_path;
        delete valuesChangedDuringRefresh["dataset.class_names"];
        delete valuesChangedDuringRefresh["dataset.classes_file_path"];
        delete valuesChangedDuringRefresh.class_names;
        delete valuesChangedDuringRefresh.classes_file_path;
      }
      setYamlValidationErrors(nextPayload.validationErrors ?? []);
      setImportReport(nextPayload.importReport ?? null);
      applyPayload(nextPayload, {
        persist: true,
        preserveFormValues: {
          ...(changedPath === "operation_mode"
            ? submittedFormValues
            : submittedObjectDetectionValues),
          ...valuesChangedDuringRefresh,
        },
        preserveReference: changedPath !== "operation_mode",
        preserveSelection: true,
        restoreDraft: false,
      });
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        return;
      }
      setErrorMessage(
        getRequestErrorMessage(
          error,
          "Unable to refresh the dynamic form fields.",
        ),
      );
    } finally {
      if (dynamicFormAbortControllerRef.current === abortController) {
        dynamicFormAbortControllerRef.current = null;
      }
    }
  }

  function updateSelection(nextPartial: SelectionState) {
    setHasYamlBeenValidated(false);
    setYamlValidationErrors([]);
    setHighlightedYamlLineNumbers([]);
    const nextSelection: SelectionState = {
      useCase: Object.prototype.hasOwnProperty.call(nextPartial, "useCase")
        ? nextPartial.useCase
        : selection.useCase,
      framework: Object.prototype.hasOwnProperty.call(nextPartial, "framework")
        ? nextPartial.framework
        : selection.framework,
      operationMode: Object.prototype.hasOwnProperty.call(nextPartial, "operationMode")
        ? nextPartial.operationMode
        : selection.operationMode,
    };
    if (nextSelection.useCase) {
      setShowUseCaseRequiredError(false);
    }
    if (nextSelection.framework) {
      setShowFrameworkRequiredError(false);
    }
    if (nextSelection.operationMode) {
      setShowOperationModeRequiredError(false);
    }
    const isOperationModeOnlyChange = (
      Object.prototype.hasOwnProperty.call(nextPartial, "operationMode")
      && !Object.prototype.hasOwnProperty.call(nextPartial, "useCase")
      && !Object.prototype.hasOwnProperty.call(nextPartial, "framework")
    );
    if (isOperationModeOnlyChange) {
      const selectedOperationMode = {
        useCase: selection.useCase ?? payload?.useCase,
        framework: selection.framework ?? payload?.framework,
        operationMode: nextSelection.operationMode,
      };
      setSelection(selectedOperationMode);
      setCustomOperationMode(nextSelection.operationMode ?? null);
      void fetchForm(selectedOperationMode, {
        preserveSelection: false,
        restoreDraft: false,
      });
      return;
    }
    if (Object.prototype.hasOwnProperty.call(nextPartial, "useCase")) {
      nextSelection.operationMode = undefined;
      setCustomOperationMode(null);
      setIsEditorStarted(false);
      setIsYamlPreviewOpen(false);
      setRawYamlText(null);
      setIsRawYamlDirty(false);
      setYamlValidationErrors([]);
      setImportReport(null);
      setHighlightedImportPaths([]);
      setHighlightedYamlPaths([]);
      setHighlightedYamlLineNumbers([]);
    }
    const isFrameworkOnlyChange = (
      Object.prototype.hasOwnProperty.call(nextPartial, "framework")
      && !Object.prototype.hasOwnProperty.call(nextPartial, "useCase")
    );
    if (isFrameworkOnlyChange && !isEditorStarted) {
      nextSelection.operationMode = undefined;
      setCustomOperationMode(null);
    }
    setSelection(nextSelection);
    void fetchForm(nextSelection, {
      preserveSelection: !isFrameworkOnlyChange || !isEditorStarted,
      restoreDraft: false,
    });
  }

  async function updateImportedSelection(
    nextUseCase: string,
    nextFramework: string,
  ) {
    if (!payload) {
      return;
    }

    setHasYamlBeenValidated(false);
    setYamlValidationErrors([]);
    setHighlightedYamlLineNumbers([]);
    setImportUseCase(nextUseCase);

    const yamlText = rawYamlText ?? yamlPreview;
    if (!yamlText.trim()) {
      setNotice({
        text: "Unable to change the use case because the imported YAML is unavailable.",
        tone: "error",
      });
      return;
    }

    setIsLoading(true);
    setErrorMessage(null);
    setNotice(null);

    try {
      const response = await fetch("/api/react-form/load", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          filename: importedFilename || payload.loadedFilename,
          framework: nextFramework,
          useCase: nextUseCase,
          yamlText,
        }),
      });
      const importResult = await parseJsonResponse<FormPayload | RawYamlPayload>(response);

      setYamlValidationErrors([]);
      if ("rawYamlText" in importResult) {
        const importedOperationMode = resolveImportedOperationMode(
          yamlText,
          selection.operationMode,
        );
        setRawYamlText(importedOperationMode
          ? upsertOperationModeInYaml(importResult.rawYamlText, importedOperationMode)
          : importResult.rawYamlText);
        setIsRawYamlDirty(false);
        setSelection((currentSelection) => ({
          ...currentSelection,
          framework: nextFramework,
          useCase: nextUseCase,
          operationMode: importedOperationMode,
        }));
        setCustomOperationMode(importedOperationMode || "");
        setShowOperationModeRequiredError(!importedOperationMode);
        return;
      }

      const nextImportReport = importResult.importReport ?? null;
      const importedOperationMode = resolveImportedOperationMode(
        yamlText,
        selection.operationMode,
      );
      const importedFieldValues = extractFieldValues(importResult.sections);
      const changedImportPaths = Array.from(new Set([
        ...getChangedFormValuePaths(formValues, importedFieldValues),
        ...(nextImportReport?.unknownPaths ?? []),
        ...(nextImportReport?.conflicts.map((conflict) => conflict.path) ?? []),
      ]));
      setImportReport(nextImportReport);
      setHighlightedImportPaths(changedImportPaths);
      setHighlightedYamlPaths((currentPaths) =>
        Array.from(new Set([...currentPaths, ...changedImportPaths])),
      );
      applyPayload(importResult, {
        persist: true,
        preserveSelection: true,
        restoreDraft: false,
      });
      setSelection({
        useCase: nextUseCase,
        framework: importResult.framework,
        operationMode: importedOperationMode,
      });
      setShowOperationModeRequiredError(!importedOperationMode);
      setRawYamlText(yamlText);
      setIsCustomConfiguration(true);
      setCustomOperationMode(importedOperationMode || "");
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to change the imported YAML selection."),
        tone: "error",
      });
    } finally {
      setIsLoading(false);
    }
  }

  function updateFieldValue(path: string, nextValue: FormValue) {
    setHasYamlBeenValidated(false);
    const fieldValue = path === "dataset.dataset_subsetname" &&
      nextValue === EMPTY_DATASET_SUBSET_OPTION
      ? ""
      : nextValue;
    const nextFormValues = {
      ...formValuesRef.current,
      [path]: fieldValue,
    };
    if (String(fieldValue).trim()) {
      if (path === "model.model_path") {
        nextFormValues["model.model_name"] = "";
        pendingYamlHighlightPathsRef.current.add("model.model_name");
        if ([
          "face_detection",
          "object_detection",
          "pose_estimation",
        ].includes(selection.useCase)) {
          nextFormValues["model.input_shape"] = "";
          pendingYamlHighlightPathsRef.current.add("model.input_shape");
        }
      } else if (path === "model.model_name") {
        nextFormValues["model.model_path"] = "";
        pendingYamlHighlightPathsRef.current.add("model.model_path");
      }
    }
    if (path === "quantization.quantizer") {
      const isOnnxQuantizer =
        String(fieldValue).trim().toLowerCase() === "onnx_quantizer";
      if (isOnnxQuantizer) {
        nextFormValues["quantization.operating_mode"] ??= "default";
      } else {
        delete nextFormValues["quantization.operating_mode"];
      }
      setPayload((currentPayload) => currentPayload
        ? {
            ...currentPayload,
            sections: syncQuantizationOperatingModeField(
              currentPayload.sections,
              fieldValue,
            ),
          }
        : currentPayload);
    }
    const selectedDatasetName = String(
      nextFormValues["dataset.dataset_name"] ?? "",
    ).trim().toLowerCase();
    const preserveObjectDetectionValues =
      selection.useCase === "object_detection"
      && selection.framework === "tensorflow";
    if (path === "dataset.dataset_name" && !preserveObjectDetectionValues) {
      Object.keys(nextFormValues).forEach((fieldPath) => {
        if (
          fieldPath.startsWith("dataset.") &&
          fieldPath !== "dataset.dataset_name"
        ) {
          delete nextFormValues[fieldPath];
        }
      });
      delete nextFormValues.class_names;
      delete nextFormValues.classes_file_path;
    } else if (
      path === "model.model_name"
      && selectedDatasetName !== "custom"
      && !preserveObjectDetectionValues
    ) {
      delete nextFormValues["dataset.class_names"];
      delete nextFormValues["dataset.classes_file_path"];
      delete nextFormValues.class_names;
      delete nextFormValues.classes_file_path;
    }
    formValuesRef.current = nextFormValues;
    setFormValues(nextFormValues);
    pendingYamlHighlightPathsRef.current.add(path);
    if (payload && path !== "operation_mode") {
      writeFormDraft(payload, nextFormValues);
    }

    if (path === "operation_mode") {
      const nextOperationMode = String(fieldValue).trim();
      const isSupported = payload?.operationModes.some(
        (option) => option.value === nextOperationMode,
      );
      if (!nextOperationMode) {
        setYamlValidationErrors([
          "Missing required field: operation_mode. Select an operation mode above to add it to the YAML.",
        ]);
        return;
      }
      if (!isSupported) {
        setYamlValidationErrors([
          `Unsupported operation_mode '${nextOperationMode}' for the detected configuration.`,
        ]);
        return;
      }

      setCustomOperationMode(nextOperationMode);
      setPayload((currentPayload) => currentPayload
        ? { ...currentPayload, operationMode: nextOperationMode }
        : currentPayload);
      setSelection((currentSelection) => ({
        ...currentSelection,
        operationMode: nextOperationMode,
      }));
      if (rawYamlText !== null) {
        const hadOperationMode = /^\s*operation_mode\s*:/m.test(rawYamlText);
        setRawYamlText(upsertOperationModeInYaml(rawYamlText, nextOperationMode));
        setHighlightedYamlPaths((currentPaths) => Array.from(new Set([
          ...currentPaths,
          "operation_mode",
        ])));
        if (!hadOperationMode) {
          setHighlightedYamlLineNumbers((currentLineNumbers) =>
            currentLineNumbers.map((lineNumber) => lineNumber + 1),
          );
        }
        setIsRawYamlDirty(true);
        return;
      }
      void refreshDynamicForm(path, nextFormValues, nextOperationMode);
      return;
    }

    if (DYNAMIC_REACT_FIELD_PATHS.has(path)) {
      void refreshDynamicForm(path, nextFormValues);
    }
  }

  async function openPathPicker(path: string, kind: PathPickerKind) {
    if (isPathPickerOpenRef.current) {
      return;
    }
    isPathPickerOpenRef.current = true;
    setNotice(null);
    try {
      const response = await fetch("/api/path-picker", {
        body: JSON.stringify({
          currentPath: String(formValuesRef.current[path] ?? ""),
          kind,
        }),
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        method: "POST",
      });
      const pickerResult = await parseJsonResponse<NativePathPickerResponse>(response);
      if (!pickerResult.canceled && pickerResult.path) {
        updateFieldValue(path, pickerResult.path);
      }
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(
          error,
          "Unable to open the native path picker. Enter an absolute path manually.",
        ),
        tone: "error",
      });
    } finally {
      isPathPickerOpenRef.current = false;
    }
  }

  async function loadYamlFile(
    file: File,
    importSelection: SelectionState = selection,
  ) {
    const selectedImportUseCase = importSelection.useCase;
    if (!selectedImportUseCase) {
      setShowUseCaseRequiredError(!selectedImportUseCase);
      return;
    }
    if (!/\.ya?ml$/i.test(file.name)) {
      setNotice({
        text: "Select a YAML file with a .yaml or .yml extension.",
        tone: "error",
      });
      return;
    }

    setImportUseCase(selectedImportUseCase);
    setActiveAction("load");
    setNotice(null);
    setErrorMessage(null);
    setHighlightedYamlPaths([]);
    setHighlightedYamlLineNumbers([]);

    const undoState: ImportUndoState = {
      customOperationMode,
      formValues,
      importedFilename,
      isCustomConfiguration,
      isEditorStarted,
      isYamlPreviewOpen,
      payload,
      rawYamlText,
      referenceAugmentationTechniques,
      referenceFormValues,
      selection,
      yamlValidationErrors,
    };

    try {
      const yamlText = await file.text();
      const response = await fetch("/api/react-form/load", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          filename: file.name,
          useCase: selectedImportUseCase,
          yamlText,
        }),
      });
      const importResult = await parseJsonResponse<FormPayload | RawYamlPayload>(response);
      setImportUndoState(undoState);
      setImportedFilename(file.name);
      setHasYamlBeenValidated(false);
      setYamlValidationErrors(importResult.validationErrors ?? []);
      if ("rawYamlText" in importResult) {
        const importedOperationMode = resolveImportedOperationMode(
          yamlText,
          importSelection.operationMode,
        );
        setImportReport(null);
        setHighlightedImportPaths([]);
        setRawYamlText(importedOperationMode
          ? upsertOperationModeInYaml(importResult.rawYamlText, importedOperationMode)
          : importResult.rawYamlText);
        setIsRawYamlDirty(false);
        setIsCustomConfiguration(true);
        setCustomOperationMode(importedOperationMode || "");
        setSelection((currentSelection) => ({
          ...currentSelection,
          operationMode: importedOperationMode,
        }));
        setShowOperationModeRequiredError(!importedOperationMode);
      } else {
        const nextImportReport = importResult.importReport ?? null;
        const importedOperationMode = resolveImportedOperationMode(
          yamlText,
          importSelection.operationMode,
        );
        const importedFieldValues = extractFieldValues(importResult.sections);
        const changedImportPaths = Array.from(new Set([
          ...getChangedFormValuePaths(formValues, importedFieldValues),
          ...(nextImportReport?.unknownPaths ?? []),
          ...(nextImportReport?.conflicts.map(
            (conflict) => conflict.path,
          ) ?? []),
        ]));
        setImportReport(nextImportReport);
        setHighlightedImportPaths(changedImportPaths);
        setHighlightedYamlPaths((currentPaths) =>
          Array.from(new Set([...currentPaths, ...changedImportPaths])),
        );
        applyPayload(importResult, {
          persist: true,
          preserveSelection: true,
          restoreDraft: false,
        });
        setSelection({
          useCase: selectedImportUseCase || importResult.useCase,
          framework: importResult.framework,
          operationMode: importedOperationMode,
        });
        setShowOperationModeRequiredError(!importedOperationMode);
        setRawYamlText(yamlText);
        setIsCustomConfiguration(importResult.customConfiguration);
        setCustomOperationMode(
          importResult.customConfiguration ? importedOperationMode || "" : null,
        );
      }
      setPendingYamlFile(null);
      setReplacementYamlFile(null);
      setReplacementDialogStep(null);
      setIsEditorStarted(true);
      setIsYamlPreviewOpen(true);
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to load the YAML file."),
        tone: "error",
      });
    } finally {
      setActiveAction(null);
    }
  }

  function handleLoadFromLocal(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    const shouldReplaceCurrentYaml = fileInputPurposeRef.current === "replace";
    fileInputPurposeRef.current = "initial";
    if (file) {
      if (shouldReplaceCurrentYaml) {
        selectReplacementYamlFile(file);
      } else {
        selectPendingYamlFile(file);
      }
    }
  }

  function handleYamlDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsYamlDragActive(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      selectPendingYamlFile(file);
    }
  }

  function hasRequiredImportUseCase(): boolean {
    const hasUseCase = Boolean(selection.useCase);
    setShowUseCaseRequiredError(!hasUseCase);
    setShowFrameworkRequiredError(false);
    setShowOperationModeRequiredError(false);
    return hasUseCase;
  }

  function selectPendingYamlFile(file: File) {
    if (!hasRequiredImportUseCase()) {
      return;
    }
    if (!/\.ya?ml$/i.test(file.name)) {
      setNotice({
        text: "Select a YAML file with a .yaml or .yml extension.",
        tone: "error",
      });
      return;
    }
    setPendingYamlFile(file);
    setNotice(null);
  }

  function openYamlFilePicker() {
    const selectedImportUseCase = selection.useCase;
    if (!hasRequiredImportUseCase()) {
      return;
    }
    setImportUseCase(selectedImportUseCase);
    fileInputPurposeRef.current = "initial";
    fileInputRef.current?.click();
  }

  function openReplacementDialog() {
    setReplacementChoice("generate");
    setReplacementYamlFile(null);
    setReplacementGenerateSelection({});
    setReplacementGeneratePayload(null);
    setReplacementImportSelection({});
    setReplacementFrameworks([]);
    setReplacementOperationModes([]);
    setReplacementDialogStep("choose");
  }

  function closeReplacementDialog() {
    setReplacementYamlFile(null);
    setIsYamlDragActive(false);
    fileInputPurposeRef.current = "initial";
    setReplacementDialogStep(null);
  }

  function handleReplacementContinue() {
    if (replacementChoice === "generate") {
      setReplacementDialogStep("configure-generate");
      return;
    }
    setReplacementDialogStep("import-file");
  }

  async function updateReplacementGenerateUseCase(nextUseCase: string) {
    setReplacementGenerateSelection({ useCase: nextUseCase });
    setReplacementGeneratePayload(null);
    setIsReplacementGenerateLoading(true);
    setNotice(null);

    try {
      const response = await fetch(
        `/api/react-form${buildQuery({ useCase: nextUseCase })}`,
        { headers: { Accept: "application/json" } },
      );
      setReplacementGeneratePayload(await parseJsonResponse<FormPayload>(response));
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to load frameworks for this use case."),
        tone: "error",
      });
    } finally {
      setIsReplacementGenerateLoading(false);
    }
  }

  async function updateReplacementGenerateFramework(nextFramework: string) {
    const nextUseCase = replacementGenerateSelection.useCase;
    if (!nextUseCase) {
      return;
    }

    setReplacementGenerateSelection({
      framework: nextFramework,
      useCase: nextUseCase,
    });
    setIsReplacementGenerateLoading(true);
    setNotice(null);

    try {
      const response = await fetch(
        `/api/react-form${buildQuery({
          framework: nextFramework,
          useCase: nextUseCase,
        })}`,
        { headers: { Accept: "application/json" } },
      );
      setReplacementGeneratePayload(await parseJsonResponse<FormPayload>(response));
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to load operation modes for this framework."),
        tone: "error",
      });
    } finally {
      setIsReplacementGenerateLoading(false);
    }
  }

  async function updateReplacementImportUseCase(nextUseCase: string) {
    setReplacementImportSelection({ useCase: nextUseCase });
    setReplacementFrameworks([]);
    setReplacementOperationModes([]);
    setReplacementYamlFile(null);
    setIsReplacementSelectionLoading(true);
    setNotice(null);

    try {
      const response = await fetch(
        `/api/react-form${buildQuery({ useCase: nextUseCase })}`,
        { headers: { Accept: "application/json" } },
      );
      const nextPayload = await parseJsonResponse<FormPayload>(response);
      setReplacementFrameworks(nextPayload.frameworks);
      setReplacementOperationModes(getSupportedOperationModes(nextPayload));
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to load operation modes for this use case."),
        tone: "error",
      });
    } finally {
      setIsReplacementSelectionLoading(false);
    }
  }

  async function updateReplacementImportFramework(nextFramework: string) {
    const nextUseCase = replacementImportSelection.useCase;
    if (!nextUseCase) {
      return;
    }

    setReplacementImportSelection({
      framework: nextFramework,
      useCase: nextUseCase,
    });
    setReplacementOperationModes([]);
    setIsReplacementSelectionLoading(true);
    setNotice(null);

    try {
      const response = await fetch(
        `/api/react-form${buildQuery({
          framework: nextFramework,
          useCase: nextUseCase,
        })}`,
        { headers: { Accept: "application/json" } },
      );
      const nextPayload = await parseJsonResponse<FormPayload>(response);
      setReplacementFrameworks(nextPayload.frameworks);
      setReplacementOperationModes(getSupportedOperationModes(nextPayload));
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to load operation modes for this framework."),
        tone: "error",
      });
    } finally {
      setIsReplacementSelectionLoading(false);
    }
  }

  function selectReplacementYamlFile(file: File) {
    if (!/\.ya?ml$/i.test(file.name)) {
      setNotice({
        text: "Select a YAML file with a .yaml or .yml extension.",
        tone: "error",
      });
      return;
    }
    setReplacementYamlFile(file);
    setNotice(null);
  }

  function openReplacementYamlFilePicker() {
    fileInputPurposeRef.current = "replace";
    fileInputRef.current?.click();
  }

  function handleReplacementYamlDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsYamlDragActive(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      selectReplacementYamlFile(file);
    }
  }

  async function handleValidateRawYaml() {
    const yamlTextToValidate = rawYamlText ?? yamlPreview;
    if (!yamlTextToValidate.trim()) {
      return;
    }
    const isValidatingRawYaml = rawYamlText !== null;

    const validationUseCase = selection.useCase || payload?.useCase || importUseCase;
    if (!validationUseCase) {
      setYamlValidationErrors(["Select a use case before validating the YAML file."]);
      return;
    }

    setActiveAction("validate");
    setNotice(null);
    setErrorMessage(null);

    try {
      const response = await fetch("/api/react-form/load", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          filename: importedFilename || "uploaded.yaml",
          useCase: validationUseCase,
          yamlText: yamlTextToValidate,
        }),
      });
      const validationResult = await parseJsonResponse<FormPayload | RawYamlPayload>(response);
      const validationErrors = validationResult.validationErrors ?? [];
      setHasYamlBeenValidated(true);
      setYamlValidationErrors(validationErrors);
      setIsRawYamlDirty(false);

      if (!isValidatingRawYaml) {
        setImportReport(
          "rawYamlText" in validationResult
            ? null
            : validationResult.importReport ?? null,
        );
        return;
      }

      if ("rawYamlText" in validationResult) {
        setRawYamlText(validationResult.rawYamlText);
        return;
      }

      if ((validationResult.validationErrors?.length ?? 0) > 0) {
        setImportReport(validationResult.importReport ?? null);
        setRawYamlText(yamlTextToValidate);
        return;
      }

      const nextImportReport = validationResult.importReport ?? null;
      const importedOperationMode = resolveImportedOperationMode(
        yamlTextToValidate,
      );
      const correctedYamlPaths = Array.from(getYamlPathLineNumbers(yamlTextToValidate).entries())
        .filter(([, lineNumber]) => highlightedYamlLineNumbers.includes(lineNumber))
        .map(([path]) => path);
      const isAffectedByYamlEdit = (fieldPath: string) =>
        correctedYamlPaths.some(
          (editedPath) =>
            fieldPath === editedPath
            || fieldPath.startsWith(`${editedPath}.`)
            || editedPath.startsWith(`${fieldPath}.`),
        );
      const untouchedFormValues = Object.fromEntries(
        Object.entries(formValuesRef.current).filter(
          ([path]) => !isAffectedByYamlEdit(path),
        ),
      ) as Record<string, FormValue>;
      const changedImportPaths = Array.from(new Set([
        ...correctedYamlPaths,
        ...(nextImportReport?.unknownPaths ?? []),
        ...(nextImportReport?.conflicts.map(
          (conflict) => conflict.path,
        ) ?? []),
      ]));
      setImportReport(nextImportReport);
      setHighlightedImportPaths(changedImportPaths);
      setHighlightedYamlPaths(correctedYamlPaths);
      setHighlightedYamlLineNumbers([]);
      applyPayload(validationResult, {
        persist: true,
        preserveFormValues: untouchedFormValues,
        preserveSelection: true,
        restoreDraft: false,
      });
      setSelection({
        useCase: validationUseCase,
        framework: validationResult.framework,
        operationMode: importedOperationMode,
      });
      setShowOperationModeRequiredError(!importedOperationMode);
      setIsCustomConfiguration(validationResult.customConfiguration);
      setCustomOperationMode(
        validationResult.customConfiguration
          ? importedOperationMode || ""
          : null,
      );
      setRawYamlText(null);
    } catch (error) {
      setHasYamlBeenValidated(true);
      setIsRawYamlDirty(false);
      setYamlValidationErrors([
        getRequestErrorMessage(error, "Unable to validate the YAML file."),
      ]);
    } finally {
      setActiveAction(null);
    }
  }

  function handleUndoImport() {
    if (!importUndoState) {
      return;
    }

    const previousState = importUndoState;
    setImportUndoState(null);
    startTransition(() => {
      setPayload(previousState.payload);
      setSelection(previousState.selection);
      setFormValues(previousState.formValues);
      setReferenceFormValues(previousState.referenceFormValues);
      setReferenceAugmentationTechniques(
        previousState.referenceAugmentationTechniques,
      );
      setIsCustomConfiguration(previousState.isCustomConfiguration);
      setCustomOperationMode(previousState.customOperationMode);
      setRawYamlText(previousState.rawYamlText);
      setIsRawYamlDirty(false);
      setImportedFilename(previousState.importedFilename);
      setYamlValidationErrors(previousState.yamlValidationErrors);
      setIsEditorStarted(previousState.isEditorStarted);
      setIsYamlPreviewOpen(previousState.isYamlPreviewOpen);
      setImportReport(null);
      setHighlightedImportPaths([]);
    });

    if (previousState.payload) {
      writeFormDraft(previousState.payload, previousState.formValues);
    }
    setNotice({ text: "YAML import undone.", tone: "info" });
  }

  async function handleResetField(field: FieldNode) {
    if (!payload) {
      return;
    }

    setHasYamlBeenValidated(false);
    setYamlValidationErrors([]);
    const currentSelection: SelectionState = {
      framework: selection.framework || payload.framework,
      operationMode: selection.operationMode,
      useCase: selection.useCase || payload.useCase,
    };
    setResettingFieldPath(field.path);
    setNotice(null);

    try {
      const response = await fetch(`/api/react-form${buildQuery(currentSelection)}`, {
        headers: { Accept: "application/json" },
      });
      const defaultPayload = await parseJsonResponse<FormPayload>(response);
      const defaultValues = extractFieldValues(defaultPayload.sections);
      const defaultValue =
        FIELD_RESET_DEFAULTS[field.path] ?? defaultValues[field.path];
      if (defaultValue === undefined) {
        throw new Error(`No default value is available for ${field.label}.`);
      }
      const nextFormValues = {
        ...formValuesRef.current,
        [field.path]: defaultValue,
      };

      formValuesRef.current = nextFormValues;
      setFormValues(nextFormValues);
      setHighlightedYamlPaths((currentPaths) =>
        currentPaths.filter((path) => path !== field.path),
      );
      writeFormDraft(payload, nextFormValues);
      if (DYNAMIC_REACT_FIELD_PATHS.has(field.path)) {
        void refreshDynamicForm(field.path, nextFormValues);
      }
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(
          error,
          `Unable to restore ${field.label}.`,
        ),
        tone: "error",
      });
    } finally {
      setResettingFieldPath(null);
    }
  }

  async function handleResetAll(preserveSelection = false): Promise<boolean> {
    if (!payload) {
      return false;
    }

    setIsResettingAll(true);
    setNotice(null);

    try {
      const response = await fetch(
        `/api/react-form${buildQuery({
          framework: selection.framework || payload.framework,
          operationMode: selection.operationMode,
          useCase: selection.useCase || payload.useCase,
        })}`,
        { headers: { Accept: "application/json" } },
      );
      const defaultPayload = await parseJsonResponse<FormPayload>(response);
      applyPayload(defaultPayload, {
        persist: true,
        preserveSelection,
        restoreDraft: false,
      });
      setHasYamlBeenValidated(false);
      setYamlValidationErrors([]);
      setHighlightedYamlPaths([]);
      setHighlightedYamlLineNumbers([]);
      return true;
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(
          error,
          "Unable to restore the configuration.",
        ),
        tone: "error",
      });
      return false;
    } finally {
      setIsResettingAll(false);
    }
  }

  async function handleGenerateReplacement() {
    const { framework, operationMode, useCase } = replacementGenerateSelection;
    if (!framework || !operationMode || !useCase) {
      return;
    }

    setIsResettingAll(true);
    setNotice(null);
    try {
      const response = await fetch(
        `/api/react-form${buildQuery({ framework, operationMode, useCase })}`,
        { headers: { Accept: "application/json" } },
      );
      const defaultPayload = await parseJsonResponse<FormPayload>(response);
      applyPayload(defaultPayload, {
        persist: true,
        restoreDraft: false,
      });
      setIsCustomConfiguration(false);
      setCustomOperationMode(null);
      setRawYamlText(null);
      setIsRawYamlDirty(false);
      setHasYamlBeenValidated(false);
      setImportedFilename("");
      setYamlValidationErrors([]);
      setImportReport(null);
      setImportUndoState(null);
      setHighlightedImportPaths([]);
      setHighlightedYamlPaths([]);
      setHighlightedYamlLineNumbers([]);
      setIsEditorStarted(true);
      setIsYamlPreviewOpen(true);
      setReplacementDialogStep(null);
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to generate the new configuration."),
        tone: "error",
      });
    } finally {
      setIsResettingAll(false);
    }
  }

  async function handleGenerateReplacement() {
    const didReset = await handleResetAll(true);
    if (!didReset) {
      return;
    }
    setIsCustomConfiguration(false);
    setCustomOperationMode(null);
    setRawYamlText(null);
    setIsRawYamlDirty(false);
    setHasYamlBeenValidated(false);
    setImportedFilename("");
    setYamlValidationErrors([]);
    setImportReport(null);
    setImportUndoState(null);
    setHighlightedImportPaths([]);
    setHighlightedYamlPaths([]);
    setHighlightedYamlLineNumbers([]);
    setIsEditorStarted(true);
    setIsYamlPreviewOpen(true);
    setReplacementDialogStep(null);
  }

  async function handleDiscardCurrentConfiguration() {
    setConfigurationDialogMode(null);
    setIsCustomConfiguration(false);
    setCustomOperationMode(null);
    setRawYamlText(null);
    setIsRawYamlDirty(false);
    setHasYamlBeenValidated(false);
    setImportedFilename("");
    setYamlValidationErrors([]);
    setImportReport(null);
    setImportUndoState(null);
    setHighlightedImportPaths([]);
    setHighlightedYamlPaths([]);
    setHighlightedYamlLineNumbers([]);
    setSelection({});
    setShowUseCaseRequiredError(false);
    setShowFrameworkRequiredError(false);
    setShowOperationModeRequiredError(false);
    setIsEditorStarted(false);
    setIsYamlPreviewOpen(true);
    await handleResetAll(true);
  }

  async function handleSaveToLocal() {
    if (!payload) {
      return;
    }

    setActiveAction("save");
    setNotice(null);
    setErrorMessage(null);

    try {
      const suggestedFilename = getDownloadFilename(
        importedFilename || payload.loadedFilename || payload.filenameSuggestion,
        "experiment-config.yaml",
      );
      const saveTarget = await requestYamlSaveTarget(suggestedFilename);
      if (saveTarget.kind === "cancelled") {
        return;
      }

      if (rawYamlText !== null) {
        await writeYamlToSaveTarget(
          saveTarget,
          rawYamlText,
          getDownloadFilename(importedFilename, suggestedFilename),
        );
        return;
      }

      const response = await fetch("/api/react-form/save", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          formValues: filterFormValuesForPayload(payload, formValues),
          framework: payload.framework,
          importedConfig: payload.importedConfig,
          omitOperationMode: isCustomConfiguration && !customOperationMode,
          operationMode: customOperationMode || selection.operationMode,
          preserveImportedConfig: isCustomConfiguration && rawYamlText !== null,
          useCase: payload.useCase,
        }),
      });
      const data = await parseJsonResponse<{ filename: string; yamlText: string }>(
        response,
      );
      await writeYamlToSaveTarget(
        saveTarget,
        data.yamlText,
        getDownloadFilename(data.filename, suggestedFilename),
      );
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(error, "Unable to save the YAML file."),
        tone: "error",
      });
    } finally {
      setActiveAction(null);
    }
  }

  async function handleCopyYamlPreview() {
    if (!yamlPreview.trim()) {
      setNotice({
        text: "No YAML preview is currently available to copy.",
        tone: "error",
      });
      return;
    }

    try {
      await navigator.clipboard.writeText(yamlPreview);
      setNotice({ text: "YAML copied to clipboard.", tone: "success" });
    } catch {
      setNotice({
        text: "Unable to copy YAML from this browser.",
        tone: "error",
      });
    }
  }

  async function handleLaunchExperiment(
    developerCloudCredentials?: DeveloperCloudCredentials,
  ) {
    if (!payload) {
      return;
    }
    if (!selection.operationMode) {
      setShowOperationModeRequiredError(true);
      setNotice({
        text: "Select an operation mode before launching the experiment.",
        tone: "error",
      });
      return;
    }

    const runWindow = window.open("", "_blank");
    if (!runWindow) {
      setNotice({
        text: "Unable to open the experiment in a new tab. Allow popups for this page and try again.",
        tone: "error",
      });
      return;
    }

    setActiveAction("launch");
    setNotice(null);
    setErrorMessage(null);

    try {
      const response = await fetch("/api/react-form/launch", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          developerCloudCredentials,
          formValues: filterFormValuesForPayload(payload, formValues),
          framework: payload.framework,
          importedConfig: payload.importedConfig,
          operationMode: selection.operationMode,
          preserveImportedConfig: isCustomConfiguration && rawYamlText !== null,
          useCase: payload.useCase,
        }),
      });
      if (response.status === 428) {
        const challenge = await parseOptionalJsonResponse<{
          credentialsRequired?: boolean;
          error?: string;
        }>(response, "Model Bench credentials are required.");
        if (challenge.credentialsRequired) {
          runWindow.close();
          setDeveloperCloudPassword("");
          setIsDeveloperCloudDialogOpen(true);
          return;
        }
        throw new Error(challenge.error || "Model Bench credentials are required.");
      }
      const data = await parseJsonResponse<{
        message: string;
        runId?: string;
        runUrl: string;
      }>(response);
      const nextRunId = data.runId || extractRunIdFromUrl(data.runUrl);
      if (!nextRunId) {
        throw new Error("The backend returned an invalid experiment URL.");
      }
      runWindow.location.replace(buildCanonicalRunPath(nextRunId));
    } catch (error) {
      runWindow.close();
      setNotice({
        text: getRequestErrorMessage(error, "Unable to launch the experiment."),
        tone: "error",
      });
    } finally {
      setActiveAction(null);
    }
  }

  function handleDeveloperCloudCredentialsSubmit() {
    const credentials = {
      password: developerCloudPassword,
      username: developerCloudUsername.trim(),
    };
    setDeveloperCloudUsername("");
    setDeveloperCloudPassword("");
    setIsDeveloperCloudDialogOpen(false);
    void handleLaunchExperiment(credentials);
  }

  async function handleAugmentationMutation(
    action: "add" | "move_down" | "move_up" | "remove",
    technique?: string,
  ) {
    if (!payload) {
      return;
    }

    setIsLoading(true);
    setNotice(null);
    setErrorMessage(null);

    const currentFormValues = filterFormValuesForPayload(payload, formValues);
    const submittedFormValues =
      action === "remove" && technique
        ? Object.fromEntries(
            Object.entries(currentFormValues).filter(
              ([path]) =>
                path !== `data_augmentation.${technique}` &&
                !path.startsWith(`data_augmentation.${technique}.`),
            ),
          )
        : currentFormValues;

    try {
      const response = await fetch("/api/react-form/augmentation", {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          action,
          formValues: submittedFormValues,
          framework: payload.framework,
          operationMode: selection.operationMode,
          selectedTechnique: selectedAugmentation,
          technique,
          useCase: payload.useCase,
        }),
      });
      const nextPayload = await parseJsonResponse<FormPayload>(response);
      const changedTechnique = technique || selectedAugmentation;
      if (action !== "remove" && changedTechnique) {
        setHighlightedYamlPaths((currentPaths) => Array.from(new Set([
          ...currentPaths,
          `data_augmentation.${changedTechnique}`,
        ])));
      } else if (changedTechnique) {
        setHighlightedYamlPaths((currentPaths) => currentPaths.filter(
          (path) => path !== `data_augmentation.${changedTechnique}` &&
            !path.startsWith(`data_augmentation.${changedTechnique}.`),
        ));
      }
      applyPayload(nextPayload, {
        persist: true,
        preserveFormValues: action === "move_down" || action === "move_up"
          ? undefined
          : submittedFormValues,
        preserveReference: true,
        preserveSelection: true,
        restoreDraft: false,
      });
      if (action === "add") {
        setSelectedAugmentation("");
      }
    } catch (error) {
      setNotice({
        text: getRequestErrorMessage(
          error,
          "Unable to update data augmentation.",
        ),
        tone: "error",
      });
    } finally {
      setIsLoading(false);
    }
  }

  function renderField(node: FieldNode) {
    const description = (
      <div className="react-field-meta">
        {node.help ? <div className="react-field-help">{node.help}</div> : null}
        <div className="react-field-path">{node.fieldPath}</div>
      </div>
    );

    const fieldValue = formValues[node.path];
    const isModified =
      !node.path.startsWith("data_augmentation.") &&
      isFormValueModified(node.path, formValues, referenceFormValues);
    const isImportHighlighted = highlightedImportPaths.includes(node.path);
    const isUnknownImportField = importReport?.unknownPaths.includes(node.path) ?? false;
    const importConflict = importReport?.conflicts.find(
      (conflict) => conflict.path === node.path,
    );

    let control = (
      <Input
        size="large"
        value={String(fieldValue ?? "")}
        onChange={(event: ChangeEvent<HTMLInputElement>) =>
          updateFieldValue(node.path, event.target.value)
        }
      />
    );

    if (
      node.control === "number"
      && !node.path.startsWith("quantization.")
    ) {
      control = (
        <Input
          max={node.max}
          min={node.min ?? 0}
          size="large"
          step={node.step}
          type="number"
          value={String(fieldValue ?? "")}
          onChange={(event: ChangeEvent<HTMLInputElement>) =>
            updateFieldValue(node.path, stripNegativeNumberInput(event.target.value))
          }
        />
      );
    } else if (node.control === "textarea") {
      control = (
        <Textarea
          rows={Math.max(
            3,
            Math.min(8, String(fieldValue ?? "").split("\n").length + 1),
          )}
          size="large"
          value={String(fieldValue ?? "")}
          onChange={(event: ChangeEvent<HTMLTextAreaElement>) =>
            updateFieldValue(node.path, event.target.value)
          }
        />
      );
    } else if (node.control === "boolean") {
      control = renderSelect(
        [
          { label: "True", value: "true" },
          { label: "False", value: "false" },
        ],
        typeof fieldValue === "boolean"
          ? fieldValue
            ? "true"
            : "false"
          : String(fieldValue ?? "false"),
        (nextValue) => updateFieldValue(node.path, nextValue === "true"),
        "Select a value",
      );
    } else if (node.control === "select") {
      control = renderSelect(
        node.options,
        String(fieldValue ?? ""),
        (nextValue) => updateFieldValue(node.path, nextValue),
        "Select a value",
      );
    }

    const hasPathPicker = node.control === "text"
      && isPathPickerField(node.path);
    if (hasPathPicker) {
      const pathPickerKind = getPathPickerKind(
        selection.useCase,
        node.path,
        String(formValues["dataset.format"] ?? ""),
      );
      control = (
        <div className="react-path-field-control">
          <Input
            size="large"
            value={String(fieldValue ?? "")}
            onChange={(event: ChangeEvent<HTMLInputElement>) =>
              updateFieldValue(node.path, event.target.value)
            }
          />
          <Button
            aria-label={`Browse for ${node.label}`}
            className="react-path-browse-action"
            icon={<RiFolderOpenLine />}
            iconOnly
            size="large"
            title={pathPickerKind === "file"
              ? "Choose a file"
              : "Choose a folder"}
            variant="secondary"
            onClick={() => openPathPicker(
              node.path,
              pathPickerKind,
            )}
          />
        </div>
      );
    }

    return (
      <div
        className="react-form-field"
        data-import-conflict={importConflict ? "true" : undefined}
        data-import-highlight={isImportHighlighted ? "true" : undefined}
        data-import-unknown={isUnknownImportField ? "true" : undefined}
        data-modified={isModified ? "true" : undefined}
        key={node.path}
      >
        <Field.Quick
          className="react-config-field-row"
          description={description}
          label={node.label}
          required={node.required}
          size="large"
        >
          <div className="react-config-field-control">{control}</div>
          {importConflict ? (
            <div className="react-import-field-warning" role="alert">
              Expected {importConflict.expectedType}, imported {importConflict.actualType}.
            </div>
          ) : isUnknownImportField ? (
            <div className="react-import-field-note">
              Unknown to this template. It will be preserved in the YAML.
            </div>
          ) : null}
          {!node.path.startsWith("data_augmentation.") ? (
            <div className="react-field-actions">
              <Button
                aria-label={`Reset ${node.label}`}
                className="react-field-reset-action"
                color="business"
                disabled={resettingFieldPath !== null}
                icon={<RiRefreshLine />}
                iconOnly
                loading={resettingFieldPath === node.path}
                size="small"
                title={`Reset ${node.label}`}
                variant="secondary"
                onClick={() => void handleResetField(node)}
              />
              <span
                aria-label={isModified ? "Modified" : "Default"}
                className="react-field-modified-dot"
                data-modified={isModified ? "true" : "false"}
                data-tooltip={isModified ? "Modified" : "Default"}
                role="status"
              />
            </div>
          ) : null}
        </Field.Quick>
      </div>
    );
  }

  const augmentationTechniqueOrder = payload
    ? getAugmentationTechniqueOrder(payload.sections)
    : [];

  function renderAugmentationManager(node: SectionNode) {
    if (node.path !== "data_augmentation" || !payload) {
      return null;
    }

    const hasActiveTechniques = node.children.length > 0;

    return (
      <div className="react-augmentation-manager">
        <div className="react-augmentation-toolbar">
          <div className="react-augmentation-picker">
            <Text variant="body-m" weight="bold">
              Technique
            </Text>
            <AugmentationTechniquePicker
              options={payload.augmentationOptions}
              placeholder="Select a technique to add"
              value={selectedAugmentation || undefined}
              onValueChange={(nextValue) => setSelectedAugmentation(nextValue)}
            />
          </div>
          <Button
            className="react-augmentation-add-action"
            color="action"
            disabled={!selectedAugmentation || isLoading}
            icon={<RiAddLine />}
            iconPosition="left"
            size="small"
            variant="primary"
            onClick={() => void handleAugmentationMutation("add")}
          >
            Add
          </Button>
        </div>
        {!hasActiveTechniques ? (
          <div className="react-augmentation-empty">
            <Text variant="body-m">
              No augmentation technique is currently active. Add one from the
              list above.
            </Text>
          </div>
        ) : null}
      </div>
    );
  }

  function renderAugmentationTechniqueOrderActions(techniqueName: string) {
    const techniqueIndex = augmentationTechniqueOrder.indexOf(techniqueName);
    const isFirstTechnique = techniqueIndex <= 0;
    const isLastTechnique =
      techniqueIndex === -1 ||
      techniqueIndex === augmentationTechniqueOrder.length - 1;

    return (
      <div
        className="react-augmentation-technique-actions"
        onClick={(event) => event.stopPropagation()}
      >
        <Button
          aria-label={`Increase priority for ${techniqueName}`}
          className="react-augmentation-priority-action"
          color="blue"
          disabled={isLoading || isFirstTechnique}
          icon={<RiArrowUpLine />}
          iconOnly
          size="small"
          title="Increase priority"
          variant="secondary"
          onClick={() =>
            void handleAugmentationMutation("move_up", techniqueName)
          }
        />
        <Button
          aria-label={`Decrease priority for ${techniqueName}`}
          className="react-augmentation-priority-action"
          color="blue"
          disabled={isLoading || isLastTechnique}
          icon={<RiArrowDownLine />}
          iconOnly
          size="small"
          title="Decrease priority"
          variant="secondary"
          onClick={() =>
            void handleAugmentationMutation("move_down", techniqueName)
          }
        />
      </div>
    );
  }

  function renderAugmentationTechniqueDeleteAction(techniqueName: string) {
    return (
      <div className="react-augmentation-technique-delete">
        <Button
          aria-label={`Delete ${techniqueName}`}
          className="react-augmentation-remove-action"
          color="blue"
          disabled={isLoading}
          icon={<RiDeleteBinLine />}
          iconOnly
          size="small"
          title="Delete"
          variant="secondary"
          onClick={() =>
            void handleAugmentationMutation("remove", techniqueName)
          }
        />
      </div>
    );
  }

  function renderNode(node: FormNode): ReactElement {
    const isDirectAugmentationField =
      node.type === "field" &&
      node.path.startsWith("data_augmentation.") &&
      node.depth === 2;

    if (isDirectAugmentationField) {
      const techniqueName = getLastPathSegment(node.path);
      return (
        <div className="react-augmentation-technique-row" key={node.path}>
          <details className="react-subsection-card" open={Boolean(parameterSearch.trim())}>
            <summary className="react-accordion-summary react-augmentation-technique-summary">
              {renderAugmentationTechniqueOrderActions(techniqueName)}
              <Text variant="body-l">{node.label}</Text>
            </summary>
            <Card className="react-accordion-panel">
              <div className="react-card-content">
                <div className="react-card-body">
                  {renderField(node)}
                </div>
              </div>
            </Card>
          </details>
          {renderAugmentationTechniqueDeleteAction(techniqueName)}
        </div>
      );
    }

    if (node.type === "field") {
      return renderField(node);
    }

    const isTopLevel = node.depth === 1;
    const isAugmentationTechnique =
      node.path.startsWith("data_augmentation.") && node.depth === 2;
    const isAugmentationSection = node.path === "data_augmentation";
    const isUnknownImportSection = importReport?.unknownSections?.includes(node.path) ?? false;
    const hasValidationError = [node.path, ...collectFieldPaths(node.children)].some(
      (path) => {
        const lineNumber = yamlPathLineNumbers.get(path);
        return lineNumber !== undefined && yamlErrorLineNumbers.has(lineNumber);
      },
    );
    const modifiedFieldCount = countModifiedFields(
      node.children,
      formValues,
      referenceFormValues,
    ) + (isAugmentationSection
      ? countChangedAugmentationTechniques(
          getAugmentationTechniqueOrder([node]),
          referenceAugmentationTechniques,
        )
      : 0);
    const renderedDetails = (
      <details
        className={isAugmentationSection ? "react-form-card react-augmentation-section-card" : isTopLevel ? "react-form-card" : "react-subsection-card"}
        data-import-unknown={isUnknownImportSection ? "true" : undefined}
        data-modified={modifiedFieldCount > 0 ? "true" : undefined}
        key={node.path}
        open={Boolean(parameterSearch.trim())}
      >
        <summary className={isAugmentationTechnique ? "react-accordion-summary react-augmentation-technique-summary" : "react-accordion-summary"}>
          {isAugmentationTechnique
            ? renderAugmentationTechniqueOrderActions(getLastPathSegment(node.path))
            : null}
          <Text variant={isTopLevel ? "title-h4" : "body-l"}>{node.label}</Text>
          {!isAugmentationTechnique ? (
            hasValidationError ? (
              <span className="react-section-error-state">Error</span>
            ) : isUnknownImportSection ? (
              <span className="react-section-custom-state">Custom</span>
            ) : modifiedFieldCount > 0 ? (
              <span className="react-section-modified-count">
                {modifiedFieldCount} modified
              </span>
            ) : (
              <span className="react-section-default-state">Default</span>
            )
          ) : null}
        </summary>
        <Card className="react-accordion-panel">
          <div className="react-card-content">
            {renderAugmentationManager(node)}
            <div className="react-card-body">
              {node.help ? (
                <div className="react-section-help">{node.help}</div>
              ) : null}
              {node.children.map((child) => renderNode(child))}
            </div>
          </div>
        </Card>
      </details>
    );

    if (isAugmentationTechnique) {
      const techniqueName = getLastPathSegment(node.path);
      return (
        <div className="react-augmentation-technique-row" key={node.path}>
          {renderedDetails}
          {renderAugmentationTechniqueDeleteAction(techniqueName)}
        </div>
      );
    }

    return renderedDetails;
  }

  const isBusy =
    activeAction !== null || isResettingAll || resettingFieldPath !== null;
  const hasConfigurationChanges = payload
    ? countModifiedFields(
        payload.sections,
        formValues,
        referenceFormValues,
      ) + countChangedAugmentationTechniques(
        getAugmentationTechniqueOrder(payload.sections),
        referenceAugmentationTechniques,
      ) > 0
    : false;
  const noticeClassName = notice
    ? `react-state-panel react-state-panel-${notice.tone}`
    : "";
  const heroUseCase = formatSelectionLabel(payload?.useCase || selection.useCase);
  const importUseCaseLabel = selection.useCase
    ? formatSelectionLabel(selection.useCase)
    : "";
  const heroFramework = formatSelectionLabel(selection.framework);
  const heroOperationMode = formatSelectionLabel(selection.operationMode);
  const operationModeOptions = payload && selection.framework
    ? getSupportedOperationModes(payload)
    : [];
  const editorFilename = summarizePath(
    importedFilename || payload?.loadedFilename || payload?.filenameSuggestion,
  );
  const displayedYamlPreview = rawYamlText ?? (
    isYamlPreviewLoading && !yamlPreview
      ? "Generating YAML preview..."
      : yamlPreview
  );
  const isYamlValidationPending = !hasYamlBeenValidated;
  const isYamlValidatedSuccessfully =
    !isYamlValidationPending && yamlValidationErrors.length === 0;
  const {
    errorLineNumbers: yamlErrorLineNumbers,
    sectionLineNumbers: yamlErrorSectionLineNumbers,
  } = getYamlErrorLineNumbers(
    yamlValidationErrors,
    displayedYamlPreview,
  );
  useEffect(() => {
    if (!isYamlValidationPending) {
      rawYamlErrorLineNumbersRef.current = yamlErrorLineNumbers;
    }
  }, [displayedYamlPreview, isYamlValidationPending, yamlValidationErrors]);
  const firstYamlErrorLineNumber = yamlErrorLineNumbers.size
    ? Math.min(...yamlErrorLineNumbers)
    : null;
  const yamlErrorScrollKey = firstYamlErrorLineNumber === null || isRawYamlDirty
    ? ""
    : `${firstYamlErrorLineNumber}:${yamlValidationErrors.join("\n")}`;
  useEffect(() => {
    if (!yamlErrorScrollKey || firstYamlErrorLineNumber === null) {
      lastAutoScrolledYamlErrorRef.current = "";
      return;
    }
    if (lastAutoScrolledYamlErrorRef.current === yamlErrorScrollKey) {
      return;
    }

    lastAutoScrolledYamlErrorRef.current = yamlErrorScrollKey;
    setIsYamlPreviewOpen(true);

    const scrollToYamlErrorLine = (attempt: number) => {
      const textarea = yamlEditorContentRef.current?.querySelector("textarea");
      if (!textarea) {
        if (attempt < 2) {
          window.requestAnimationFrame(() => scrollToYamlErrorLine(attempt + 1));
        }
        return;
      }

      const computedStyle = window.getComputedStyle(textarea);
      const fontSize = Number.parseFloat(computedStyle.fontSize) || 14;
      const lineHeight = Number.parseFloat(computedStyle.lineHeight)
        || fontSize * 1.4;
      const targetScrollTop = Math.max(
        0,
        (firstYamlErrorLineNumber - 1) * lineHeight - lineHeight * 4,
      );
      textarea.scrollTo({ top: targetScrollTop, behavior: "smooth" });
      if (yamlGutterRef.current) {
        yamlGutterRef.current.scrollTop = targetScrollTop;
      }
      if (yamlHighlightRef.current) {
        yamlHighlightRef.current.scrollTop = targetScrollTop;
      }
    };

    window.requestAnimationFrame(() => scrollToYamlErrorLine(0));
  }, [firstYamlErrorLineNumber, isRawYamlDirty, yamlErrorScrollKey]);
  const yamlPathLineNumbers = getYamlPathLineNumbers(displayedYamlPreview);
  const yamlChangedLineNumbers = new Set([
    ...highlightedYamlLineNumbers,
    ...highlightedYamlPaths.flatMap((path) => {
      const lineNumber = yamlPathLineNumbers.get(path);
      return lineNumber ? [lineNumber] : [];
    }),
  ]);
  const visibleSections = payload
    ? filterFormNodes(payload.sections, parameterSearch)
    : [];
  return (
    <main className="react-form-shell">
      <input
        accept=".yaml,.yml"
        hidden
        ref={fileInputRef}
        type="file"
        onChange={handleLoadFromLocal}
      />
      {isDeveloperCloudDialogOpen ? (
        <div className="react-import-backdrop">
          <form
            aria-labelledby="developer-cloud-dialog-title"
            aria-modal="true"
            className="react-import-dialog react-developer-cloud-dialog"
            role="dialog"
            onSubmit={(event) => {
              event.preventDefault();
              handleDeveloperCloudCredentialsSubmit();
            }}
          >
            <div className="react-import-dialog-header">
              <div>
                <Text id="developer-cloud-dialog-title" variant="title-h4">
                  Model Bench credentials
                </Text>
                <Text variant="body-m">
                  Sign in to Model Bench to launch this experiment.
                </Text>
                <a
                  href="https://my.st.com/login"
                  rel="noopener noreferrer"
                  target="_blank"
                >
                  Open the ST sign-in page
                </a>
              </div>
            </div>
            <div className="react-import-dialog-body">
              <div className="react-import-section react-developer-cloud-fields">
                <label>
                  <span>Username</span>
                  <input
                    autoComplete="username"
                    autoFocus
                    required
                    type="text"
                    value={developerCloudUsername}
                    onChange={(event) => setDeveloperCloudUsername(event.target.value)}
                  />
                </label>
                <label>
                  <span>Password</span>
                  <input
                    autoComplete="current-password"
                    required
                    type="password"
                    value={developerCloudPassword}
                    onChange={(event) => setDeveloperCloudPassword(event.target.value)}
                  />
                </label>
                <Text className="react-developer-cloud-privacy" variant="body-s">
                  Credentials are used only for this run and are not saved in the YAML or logs.
                </Text>
              </div>
            </div>
            <div className="react-import-dialog-actions">
              <button
                className="react-new-configuration-cancel"
                type="button"
                onClick={() => {
                  setDeveloperCloudUsername("");
                  setDeveloperCloudPassword("");
                  setIsDeveloperCloudDialogOpen(false);
                }}
              >
                Cancel
              </button>
              <Button
                className="react-new-configuration-confirm"
                color="business"
                disabled={!developerCloudUsername.trim() || !developerCloudPassword}
                type="submit"
                variant="primary"
              >
                Connect and launch
              </Button>
            </div>
          </form>
        </div>
      ) : null}
      {activeAction === "load" ? (
        <div
          aria-label="Loading YAML file"
          aria-live="polite"
          className="react-yaml-loading-backdrop"
          role="status"
        >
          <div className="react-yaml-loading-panel">
            <div aria-hidden="true" className="react-loading-spinner" />
            <Text variant="body-l" weight="medium">
              Loading YAML file...
            </Text>
          </div>
        </div>
      ) : null}
      {configurationDialogMode ? (
        <div className="react-new-configuration-backdrop">
          <div
            aria-labelledby="new-configuration-dialog-title"
            aria-modal="true"
            className="react-new-configuration-dialog-shell"
            role="dialog"
          >
            <div className="react-new-configuration-dialog">
              <Text
                className="react-new-configuration-dialog-title"
                id="new-configuration-dialog-title"
                variant="title-h4"
              >
                <RiErrorWarningLine
                  aria-hidden="true"
                  className="react-new-configuration-dialog-warning-icon"
                />
                {configurationDialogMode === "close"
                  ? "Close current Configuration"
                  : configurationDialogMode === "reset"
                    ? "Reset all parameters"
                    : "Restart configuration"}
              </Text>
              <div className="react-new-configuration-dialog-message">
                <Text variant="body-m">
                  {configurationDialogMode === "close"
                    ? "Closing the current configuration will discard any unsaved changes."
                    : configurationDialogMode === "reset"
                      ? "Resetting all parameters will discard your changes and restore their default values."
                      : "Restarting will discard the current configuration."}
                </Text>
                <Text variant="body-m">
                  {configurationDialogMode === "close"
                    ? "Save the configuration before closing to keep the changes."
                    : configurationDialogMode === "reset"
                      ? "Save the current file first if you want to keep these changes."
                      : "Save the current file first to keep the changes."}
                </Text>
              </div>
              <div className="react-new-configuration-dialog-actions">
                <button
                  className="react-new-configuration-cancel"
                  type="button"
                  onClick={() => setConfigurationDialogMode(null)}
                >
                  Cancel
                </button>
                <Button
                  className="react-new-configuration-confirm"
                  color="business"
                  variant="primary"
                  onClick={() => {
                    if (configurationDialogMode === "reset") {
                      setConfigurationDialogMode(null);
                      void handleResetAll();
                      return;
                    }
                    void handleDiscardCurrentConfiguration();
                  }}
                >
                  Confirm
                </Button>
              </div>
            </div>
          </div>
        </div>
      ) : null}
      {replacementDialogStep ? (
        <div className="react-yaml-replace-backdrop">
          <div
            aria-labelledby="yaml-replace-dialog-title"
            aria-modal="true"
            className="react-yaml-replace-dialog"
            role="dialog"
          >
            {replacementDialogStep === "choose" ? (
              <>
                <Text
                  className="react-yaml-replace-title"
                  id="yaml-replace-dialog-title"
                  variant="title-h4"
                >
                  Replace current configuration
                </Text>
                <div className="react-yaml-replace-body">
                  <Text className="react-yaml-replace-prompt" variant="body-m" weight="bold">
                    Choose how to replace your current YAML configuration
                  </Text>
                  <div className="react-yaml-replace-options" role="radiogroup">
                    <label
                      className="react-yaml-replace-option"
                      data-selected={replacementChoice === "generate" ? "true" : undefined}
                    >
                      <input
                        checked={replacementChoice === "generate"}
                        name="yaml-replacement-choice"
                        type="radio"
                        value="generate"
                        onChange={() => setReplacementChoice("generate")}
                      />
                      <RiFileAddLine aria-hidden="true" />
                      <span className="react-yaml-replace-option-copy">
                        <span className="react-yaml-replace-option-title">Generate default YAML</span>
                        <span className="react-yaml-replace-option-description">
                          Create a new configuration by selecting a use case, framework, and operation mode.
                        </span>
                      </span>
                    </label>
                    <label
                      className="react-yaml-replace-option"
                      data-selected={replacementChoice === "import" ? "true" : undefined}
                    >
                      <input
                        checked={replacementChoice === "import"}
                        name="yaml-replacement-choice"
                        type="radio"
                        value="import"
                        onChange={() => setReplacementChoice("import")}
                      />
                      <RiUpload2Line aria-hidden="true" />
                      <span className="react-yaml-replace-option-copy">
                        <span className="react-yaml-replace-option-title">Import YAML</span>
                        <span className="react-yaml-replace-option-description">
                          Select a YAML file to replace the current configuration.
                        </span>
                      </span>
                    </label>
                  </div>
                </div>
                <div className="react-yaml-replace-footer">
                  <span className="react-yaml-replace-note">
                    <span aria-hidden="true" className="react-yaml-replace-note-icon">!</span>
                    The current configuration will be replaced only after confirmation.
                  </span>
                  <span className="react-yaml-replace-footer-actions">
                    <button
                      className="react-new-configuration-cancel"
                      type="button"
                      onClick={closeReplacementDialog}
                    >
                      Cancel
                    </button>
                    <Button
                      className="react-yaml-replace-primary"
                      color="business"
                      icon={<RiArrowRightLine />}
                      iconPosition="right"
                      variant="primary"
                      onClick={handleReplacementContinue}
                    >
                      Continue
                    </Button>
                  </span>
                </div>
              </>
            ) : replacementDialogStep === "import-file" ? (
              <>
                <Text
                  className="react-yaml-replace-title"
                  id="yaml-replace-dialog-title"
                  variant="title-h4"
                >
                  Replace current configuration
                </Text>
                <div className="react-yaml-replace-body">
                  <Text className="react-yaml-replace-prompt" variant="body-m" weight="bold">
                    Select a YAML file to replace the current configuration
                  </Text>
                  <div className="react-yaml-replace-import-selectors">
                    <div className="react-workflow-step">
                      <div className="react-workflow-step-heading">
                        <StepBadge number="1" />
                        <span>Use case</span>
                      </div>
                      <div className="react-workflow-control">
                        {renderSelect(
                          payload?.useCases ?? [],
                          replacementImportSelection.useCase,
                          (nextValue) => void updateReplacementImportUseCase(nextValue),
                          "Select use case",
                          "medium",
                        )}
                      </div>
                    </div>
                    <div className="react-workflow-step">
                      <div className="react-workflow-step-heading">
                        <StepBadge number="2" />
                        <span>Framework (optional)</span>
                      </div>
                      <div className="react-workflow-control">
                        {renderFrameworkSelector(
                          replacementFrameworks,
                          replacementImportSelection.framework,
                          (nextValue) => void updateReplacementImportFramework(nextValue),
                          !replacementImportSelection.useCase || isReplacementSelectionLoading,
                        )}
                      </div>
                    </div>
                    <div className="react-workflow-step">
                      <div className="react-workflow-step-heading">
                        <StepBadge number="3" />
                        <span>Operation mode (optional)</span>
                      </div>
                      <div className="react-workflow-control">
                        {renderSelect(
                          lowercaseOptionLabels(replacementOperationModes),
                          replacementImportSelection.operationMode,
                          (nextValue) => setReplacementImportSelection((currentSelection) => ({
                            ...currentSelection,
                            operationMode: nextValue,
                          })),
                          isReplacementSelectionLoading
                            ? "Loading operation modes..."
                            : "Select operation mode",
                          "medium",
                        )}
                      </div>
                    </div>
                  </div>
                  {replacementYamlFile ? (
                    <div className="react-yaml-pending-file react-yaml-replacement-file" aria-live="polite">
                      <RiFileCheckLine
                        aria-hidden="true"
                        className="react-yaml-pending-file-icon"
                      />
                      <span className="react-yaml-pending-file-details">
                        <span className="react-yaml-pending-file-name">
                          {replacementYamlFile.name}
                        </span>
                        <span className="react-yaml-pending-file-metadata">
                          {formatLocalFileSize(replacementYamlFile.size)} · {formatLocalFileModified(replacementYamlFile.lastModified)}
                        </span>
                      </span>
                      <span className="react-yaml-pending-file-actions">
                        <Button
                          className="react-yaml-pending-file-replace"
                          icon={<RiArrowLeftRightLine />}
                          iconPosition="left"
                          variant="secondary"
                          onClick={openReplacementYamlFilePicker}
                        >
                          Replace
                        </Button>
                        <Button
                          className="react-yaml-pending-file-remove"
                          icon={<RiDeleteBinLine />}
                          iconPosition="left"
                          variant="secondary"
                          onClick={() => setReplacementYamlFile(null)}
                        >
                          Remove
                        </Button>
                      </span>
                    </div>
                  ) : (
                    <div
                      className="react-yaml-drop-zone react-yaml-replace-drop-zone"
                      data-dragging={isYamlDragActive ? "true" : undefined}
                      role="button"
                      tabIndex={0}
                      onClick={openReplacementYamlFilePicker}
                      onDragEnter={(event) => {
                        event.preventDefault();
                        setIsYamlDragActive(true);
                      }}
                      onDragLeave={(event) => {
                        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                          setIsYamlDragActive(false);
                        }
                      }}
                      onDragOver={(event) => event.preventDefault()}
                      onDrop={handleReplacementYamlDrop}
                      onKeyDown={(event) => {
                        if (event.key === "Enter" || event.key === " ") {
                          event.preventDefault();
                          openReplacementYamlFilePicker();
                        }
                      }}
                    >
                      <RiUpload2Line aria-hidden="true" />
                      <span>Drag and drop a YAML file here</span>
                      <span className="react-yaml-replace-drop-or">or</span>
                      <Button
                        className="react-yaml-choose-file-action"
                        icon={<RiFolderOpenLine />}
                        iconPosition="left"
                        variant="secondary"
                        onClick={(event) => {
                          event.stopPropagation();
                          openReplacementYamlFilePicker();
                        }}
                      >
                        Choose file
                      </Button>
                    </div>
                  )}
                </div>
                <div className="react-yaml-replace-footer react-yaml-replace-import-footer">
                  <button
                    className="react-yaml-replace-previous"
                    type="button"
                    onClick={() => setReplacementDialogStep("choose")}
                  >
                    <RiArrowLeftLine aria-hidden="true" />
                    Previous
                  </button>
                  <span className="react-yaml-replace-note">
                    <span aria-hidden="true" className="react-yaml-replace-note-icon">!</span>
                    The current configuration will be replaced after import.
                  </span>
                  <span className="react-yaml-replace-footer-actions">
                    <button
                      className="react-new-configuration-cancel"
                      type="button"
                      onClick={closeReplacementDialog}
                    >
                      Cancel
                    </button>
                    <Button
                      className="react-yaml-replace-primary"
                      color="business"
                      disabled={
                        !replacementYamlFile
                        || !replacementImportSelection.useCase
                        || isReplacementSelectionLoading
                        || activeAction === "load"
                      }
                      loading={activeAction === "load"}
                      variant="primary"
                      onClick={() => replacementYamlFile && void loadYamlFile(
                        replacementYamlFile,
                        replacementImportSelection,
                      )}
                    >
                      Import YAML
                    </Button>
                  </span>
                </div>
              </>
            ) : (
              <>
                <Text
                  className="react-yaml-replace-title"
                  id="yaml-replace-dialog-title"
                  variant="title-h4"
                >
                  Generate a new YAML
                </Text>
                <div className="react-yaml-replace-body">
                  <Text className="react-yaml-replace-prompt" variant="body-m" weight="bold">
                    Select the parameters for your new experience
                  </Text>
                  <div className="react-yaml-replace-generate-steps">
                    <div className="react-workflow-step">
                      <div className="react-workflow-step-heading">
                        <StepBadge number="1" />
                        <span>Use case</span>
                      </div>
                      <div className="react-workflow-control">
                        {renderSelect(
                          payload?.useCases ?? [],
                          replacementGenerateSelection.useCase,
                          (nextValue) => void updateReplacementGenerateUseCase(nextValue),
                          "Select use case",
                          "medium",
                        )}
                      </div>
                    </div>
                    <div className="react-workflow-step">
                      <div className="react-workflow-step-heading">
                        <StepBadge number="2" />
                        <span>Framework</span>
                      </div>
                      <div className="react-workflow-control">
                        {renderFrameworkSelector(
                          replacementGeneratePayload?.frameworks ?? [],
                          replacementGenerateSelection.framework,
                          (nextValue) => void updateReplacementGenerateFramework(nextValue),
                          !replacementGenerateSelection.useCase || isReplacementGenerateLoading,
                        )}
                      </div>
                    </div>
                    <div className="react-workflow-step">
                      <div className="react-workflow-step-heading">
                        <StepBadge number="3" />
                        <span>Operation mode</span>
                      </div>
                      <div className="react-workflow-control">
                        {renderSelect(
                          replacementGenerateSelection.framework && replacementGeneratePayload
                            ? lowercaseOptionLabels(getSupportedOperationModes(replacementGeneratePayload))
                            : [],
                          replacementGenerateSelection.operationMode,
                          (nextValue) => setReplacementGenerateSelection((currentSelection) => ({
                            ...currentSelection,
                            operationMode: nextValue,
                          })),
                          isReplacementGenerateLoading
                            ? "Loading operation modes..."
                            : "Select operation mode",
                          "medium",
                        )}
                      </div>
                    </div>
                  </div>
                  <div className="react-yaml-replace-warning">
                    <RiErrorWarningLine aria-hidden="true" />
                    <span>Generating will replace the current configuration and discard unsaved changes.</span>
                  </div>
                </div>
                <div className="react-yaml-replace-footer">
                  <button
                    className="react-yaml-replace-previous"
                    type="button"
                    onClick={() => setReplacementDialogStep("choose")}
                  >
                    <RiArrowLeftLine aria-hidden="true" />
                    Previous
                  </button>
                  <span className="react-yaml-replace-footer-actions">
                    <button
                      className="react-new-configuration-cancel"
                      type="button"
                      onClick={closeReplacementDialog}
                    >
                      Cancel
                    </button>
                    <Button
                      className="react-yaml-replace-primary"
                      color="business"
                      disabled={
                        !replacementGenerateSelection.useCase
                        || !replacementGenerateSelection.framework
                        || !replacementGenerateSelection.operationMode
                        || isReplacementGenerateLoading
                        || isResettingAll
                      }
                      loading={isResettingAll}
                      variant="primary"
                      onClick={() => void handleGenerateReplacement()}
                    >
                      Generate new YAML
                    </Button>
                  </span>
                </div>
              </>
            )}
          </div>
        </div>
      ) : null}
      <Card className="react-form-hero">
        <div className="react-form-hero-copy">
          <Text className="react-form-hero-kicker" variant="caption" weight="bold">
            MODEL FACTORY
          </Text>
          <div className="react-form-hero-title-row">
            <img
              alt="Model Factory"
              className="react-form-hero-logo"
              src={modelFactoryLogo}
            />
            <Text className="react-form-hero-title" variant="title-h3">
              <button
                className="react-form-hero-title-action"
                title="Return to the start page"
                type="button"
                onClick={() => void handleDiscardCurrentConfiguration()}
              >
                ST Edge AI Model Configurator
              </button>
            </Text>
          </div>
          <Text className="react-form-hero-description" variant="body-m" weight="medium">
            Select the use case, framework, and mode to generate the YAML file.
          </Text>
        </div>
      </Card>

      {payload ? (
        <section
          className="react-form-workflow-card"
          data-editor-started={isEditorStarted ? "true" : "false"}
        >
          {isEditorStarted ? (
            <div className="react-workflow-home-action">
              <Button
                className="react-yaml-new-configuration-action"
                color="business"
                icon={<RiFileAddLine />}
                iconPosition="left"
                size="small"
                title="Create or import a new configuration"
                variant="secondary"
                onClick={openReplacementDialog}
              >
                New
              </Button>
            </div>
          ) : null}
          <div
            className="react-workflow-step"
            data-required-error={showUseCaseRequiredError ? "true" : undefined}
          >
            <div className="react-workflow-step-heading">
              <StepBadge number="1" />
              <span>Use case</span>
            </div>
            <div className="react-workflow-control">
              {renderSelect(
                payload.useCases,
                selection.useCase,
                (nextValue) => {
                  setShowUseCaseRequiredError(false);
                  if (isCustomConfiguration) {
                    void updateImportedSelection(
                      nextValue,
                      selection.framework ?? payload.framework,
                    );
                  } else {
                    updateSelection({
                      useCase: nextValue,
                      framework: undefined,
                      operationMode: undefined,
                    });
                  }
                },
                "Select use case",
                "medium",
              )}
            </div>
          </div>
          <div
            className="react-workflow-step react-workflow-step-framework"
            data-required-error={showFrameworkRequiredError ? "true" : undefined}
          >
            <div className="react-workflow-step-heading">
              <StepBadge number="2" />
              <span>Framework</span>
            </div>
            <div className="react-workflow-control">
              {renderFrameworkSelector(
                payload.frameworks,
                selection.framework,
                (nextValue) => {
                  setShowFrameworkRequiredError(false);
                  if (isCustomConfiguration) {
                    void updateImportedSelection(
                      selection.useCase ?? payload.useCase,
                      nextValue,
                    );
                  } else {
                    updateSelection({ framework: nextValue });
                  }
                },
                !selection.useCase,
              )}
            </div>
          </div>
          <div
            className="react-workflow-step"
            data-required-error={showOperationModeRequiredError ? "true" : undefined}
          >
            <div className="react-workflow-step-heading">
              <StepBadge number="3" />
              <span>Operation mode</span>
            </div>
            <div className="react-workflow-control">
              {renderSelect(
                lowercaseOptionLabels(operationModeOptions),
                selection.operationMode,
                (nextValue) => {
                  setShowOperationModeRequiredError(false);
                  if (isCustomConfiguration) {
                    updateFieldValue("operation_mode", nextValue);
                    return;
                  }
                  updateSelection({ operationMode: nextValue });
                },
                "Select operation mode",
                "medium",
              )}
            </div>
          </div>
        </section>
      ) : null}

      {isLoading && !payload ? (
        <section className="react-state-panel" style={{ display: "flex", alignItems: "center", gap: "12px" }}>
          <div aria-hidden="true" className="react-loading-spinner" />
          <Text variant="body-l" weight="medium">
            Loading form definition...
          </Text>
        </section>
      ) : null}

      {errorMessage ? (
        <section className="react-state-panel react-state-panel-error">
          <Text variant="body-l" weight="bold">
            {errorMessage}
          </Text>
        </section>
      ) : null}

      {notice ? (
        <section className={noticeClassName} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: "12px" }}>
          <Text variant="body-l" weight="bold">
            {notice.text}
          </Text>
          <button
            aria-label="Dismiss notification"
            className="react-notice-dismiss"
            onClick={() => setNotice(null)}
          >
            ×
          </button>
        </section>
      ) : null}

      {payload ? (
        <section
          className="react-yaml-editor-shell"
          data-busy={isBusy ? "true" : "false"}
          data-editor-started={isEditorStarted ? "true" : "false"}
        >
          <div className="react-pane-header react-yaml-shell-header">
            <div className="react-yaml-shell-header-left">
              <span className="react-configuration-heading">
                <StepBadge number="4" />
                <Text variant="caption" weight="bold">Configuration</Text>
              </span>
              {isEditorStarted && isYamlPreviewOpen ? (
                <div className="react-yaml-file-tab" title={`Open YAML: ${editorFilename}`}>
                  <RiFileTextLine aria-hidden="true" />
                  <span className="react-yaml-file-identity">
                    <span className="react-yaml-file-name" title={editorFilename}>
                      {editorFilename}
                    </span>
                    {isEditorDraftSaved !== null ? (
                      <span
                        aria-label={isEditorDraftSaved
                          ? "Automatically saved in this browser"
                          : "Automatic save unavailable"}
                        className="react-yaml-autosave-status"
                        data-saved={isEditorDraftSaved ? "true" : "false"}
                        title={isEditorDraftSaved
                          ? `Draft for ${editorFilename} saved automatically in this browser.\nAt launch, the application writes the YAML to .yaml_generator_runs/<run-id>/${editorFilename} and uses that file to start the experiment.\nClick Save to create an additional copy in a dedicated folder.`
                          : "Automatic draft backup is unavailable. Click Save to choose a local folder."}
                      >
                        <RiSaveLine aria-hidden="true" />
                      </span>
                    ) : null}
                  </span>
                </div>
              ) : null}
            </div>
            {isEditorStarted ? (
              <div className="react-yaml-shell-header-right">
                <div className="react-yaml-preview-actions">
                  <Button
                    className="react-yaml-launch-action"
                    color="action"
                    data-primary={isYamlValidatedSuccessfully ? "true" : undefined}
                    disabled={rawYamlText !== null || isYamlValidationPending || yamlValidationErrors.length > 0}
                    icon={<StepActionIcon number="5" icon={<RiPlayCircleLine />} />}
                    iconPosition="left"
                    loading={activeAction === "launch"}
                    size="small"
                    variant={isYamlValidatedSuccessfully ? "primary" : "secondary"}
                    onClick={() => void handleLaunchExperiment()}
                  >
                    Launch experiment
                  </Button>
                  <Button
                    className="react-yaml-launch-action"
                    icon={<RiDownloadCloud2Line />}
                    iconPosition="left"
                    loading={activeAction === "save"}
                    size="small"
                    title="Download the YAML configuration"
                    variant="secondary"
                    onClick={() => void handleSaveToLocal()}
                  >
                    Download YAML
                  </Button>
                </div>
              </div>
            ) : null}
          </div>
          <div
            aria-disabled={!isEditorStarted}
            className="react-yaml-fields-pane"
            data-locked={!isEditorStarted || rawYamlText !== null ? "true" : undefined}
            inert={!isEditorStarted || rawYamlText !== null ? true : undefined}
          >
            {selection.operationMode ? (
              <>
                <label className="react-parameter-search">
                  <RiSearchLine aria-hidden="true" />
                  <input
                    aria-label="Search parameters"
                    placeholder="Search parameters"
                    type="search"
                    value={parameterSearch}
                    onChange={(event) => setParameterSearch(event.target.value)}
                  />
                </label>
                <div className="react-form-grid">
                  {visibleSections.map((section: FormNode) => renderNode(section))}
                  {parameterSearch.trim() && visibleSections.length === 0 ? (
                    <Text className="react-parameter-search-empty" variant="body-m">
                      No parameters found.
                    </Text>
                  ) : null}
                </div>
                <div className="react-reset-all-footer">
                  <button
                    aria-busy={isResettingAll}
                    className="react-reset-all-action"
                    data-modified={hasConfigurationChanges ? "true" : undefined}
                    disabled={isBusy || !hasConfigurationChanges}
                    type="button"
                    onClick={() => setConfigurationDialogMode("reset")}
                  >
                    <span>Reset all</span>
                    <RiRefreshLine aria-hidden="true" />
                  </button>
                </div>
              </>
            ) : null}
          </div>
          <div className="react-yaml-preview-pane">
            {isEditorStarted ? (
              <>
                <div
                  className="react-yaml-diagnostics"
                  data-status={activeAction === "validate"
                    ? "checking"
                    : isYamlValidationPending
                      ? "pending"
                    : yamlValidationErrors.length
                      ? "error"
                      : "valid"}
                  aria-busy={activeAction === "validate"}
                  aria-live="polite"
                  title={isYamlValidationPending
                    ? "The YAML must be validated before it can be launched."
                    : yamlValidationErrors.join("\n") || "No YAML errors detected"}
                >
                  {activeAction === "validate" ? (
                    <span className="react-yaml-checking-spinner" aria-hidden="true" />
                  ) : (
                    <span className="react-yaml-diagnostics-dot" aria-hidden="true" />
                  )}
                  <span className="react-yaml-diagnostics-message">
                    {activeAction === "validate"
                      ? "Checking YAML with parse_config..."
                      : isYamlValidationPending
                        ? "YAML validation required"
                      : yamlValidationErrors.length === 0
                      ? "No error"
                      : `${yamlValidationErrors.length} error${yamlValidationErrors.length === 1 ? "" : "s"} detected: ${yamlValidationErrors[0]}`}
                  </span>
                  {rawYamlText !== null ? (
                    <span
                      aria-label="YAML is editable in this panel"
                      className="react-yaml-editable-status"
                      title="Edit the YAML here, then validate it again."
                    >
                      <RiEditLine aria-hidden="true" />
                      Editable
                    </span>
                  ) : null}
                  <Button
                    className="react-yaml-validate-action react-yaml-launch-action"
                    color="action"
                    data-primary={!isYamlValidatedSuccessfully ? "true" : undefined}
                    icon={<RiRefreshLine />}
                    iconPosition="left"
                    disabled={activeAction === "validate" || !displayedYamlPreview.trim()}
                    loading={activeAction === "validate"}
                    size="small"
                    title="Check the YAML syntax and configuration before launching the experiment"
                    variant={isYamlValidatedSuccessfully ? "secondary" : "primary"}
                    onClick={() => void handleValidateRawYaml()}
                  >
                    {activeAction === "validate"
                      ? "Analysing..."
                      : "Validate YAML"}
                  </Button>
                </div>
                {isYamlPreviewOpen ? (
                  <div className="react-yaml-editor-frame">
                    <div
                      aria-hidden="true"
                      className="react-yaml-editor-gutter"
                      ref={yamlGutterRef}
                    >
                      {displayedYamlPreview.split(/\r?\n/).map((_, index) => (
                        <span
                          data-error={yamlErrorLineNumbers.has(index + 1) ? "true" : undefined}
                          key={`yaml-line-${index + 1}`}
                        >
                          {index + 1}
                        </span>
                      ))}
                    </div>
                    <div
                      className="react-yaml-editor-content"
                      ref={yamlEditorContentRef}
                    >
                      <div
                        aria-hidden="true"
                        className="react-yaml-line-highlights"
                        ref={yamlHighlightRef}
                      >
                        {displayedYamlPreview.split(/\r?\n/).map((line, index) => (
                          <span
                            data-changed={line.trim() && yamlChangedLineNumbers.has(index + 1) ? "true" : undefined}
                            data-error={yamlErrorLineNumbers.has(index + 1) ? "true" : undefined}
                            data-error-scope={yamlErrorSectionLineNumbers.has(index + 1) ? "true" : undefined}
                            key={`yaml-highlight-${index + 1}`}
                          />
                        ))}
                      </div>
                      <Textarea
                        aria-label={editorFilename}
                        autoCapitalize="off"
                        autoCorrect="off"
                        className="react-yaml-preview-textarea"
                        readOnly={rawYamlText === null}
                        rows={32}
                        spellCheck={false}
                        value={displayedYamlPreview}
                        wrap="off"
                        onChange={(event) => {
                          const nextYamlText = event.target.value;
                          const currentYamlText = rawYamlText ?? "";
                          const previousLineCount = currentYamlText.split(/\r?\n/).length;
                          const nextLines = nextYamlText.split(/\r?\n/);
                          const changedLineNumber = getFirstChangedYamlLineNumber(
                            currentYamlText,
                            nextYamlText,
                          );
                          const lineCountDelta = nextLines.length - previousLineCount;
                          setHighlightedYamlLineNumbers((currentLineNumbers) => {
                            const adjustedLineNumbers = currentLineNumbers.flatMap((lineNumber) => {
                              if (lineCountDelta < 0 && lineNumber === changedLineNumber) {
                                return [];
                              }
                              if (lineNumber > changedLineNumber) {
                                return [lineNumber + lineCountDelta];
                              }
                              return [lineNumber];
                            });
                            const changedLine = nextLines[changedLineNumber - 1];
                            if (lineCountDelta >= 0 && changedLine?.trim()) {
                              adjustedLineNumbers.push(changedLineNumber);
                            }
                            return Array.from(new Set(adjustedLineNumbers.filter(
                              (lineNumber) => lineNumber > 0 && lineNumber <= nextLines.length,
                            )));
                          });
                          setRawYamlText(nextYamlText);
                          setIsRawYamlDirty(true);
                          setHasYamlBeenValidated(false);
                        }}
                        onScroll={(event) => {
                          if (yamlGutterRef.current) {
                            yamlGutterRef.current.scrollTop = event.currentTarget.scrollTop;
                          }
                          if (yamlHighlightRef.current) {
                            yamlHighlightRef.current.scrollTop = event.currentTarget.scrollTop;
                          }
                        }}
                      />
                    </div>
                  </div>
                ) : (
                  <div className="react-yaml-editor-closed" />
                )}
              </>
            ) : (
              <div className="react-yaml-start-panel">
                <RiFileAddLine className="react-yaml-start-icon" aria-hidden="true" />
                <Text className="react-yaml-start-title" variant="title-h4">
                  Choose how to start
                </Text>
                <Text className="react-yaml-start-description" variant="body-m">
                  Generate a recommended configuration from selected options or import an existing YAML file.
                </Text>
                <div className="react-yaml-start-options">
                  <article className="react-yaml-start-option">
                    <RiFileAddLine
                      aria-hidden="true"
                      className="react-yaml-start-option-icon"
                    />
                    <span className="react-yaml-start-option-title">
                      Generate default YAML
                    </span>
                    <span className="react-yaml-start-option-tags">
                      <span className="react-yaml-start-option-tag">
                        <span className="react-yaml-start-option-tag-label">Use case:</span>
                        <span className="react-yaml-start-option-tag-value">{heroUseCase}</span>
                      </span>
                      <span className="react-yaml-start-option-tag">
                        <span className="react-yaml-start-option-tag-label">Framework:</span>
                        <span className="react-yaml-start-option-tag-value">{heroFramework}</span>
                      </span>
                      <span className="react-yaml-start-option-tag">
                        <span className="react-yaml-start-option-tag-label">Operation mode:</span>
                        <span className="react-yaml-start-option-tag-value">{heroOperationMode}</span>
                      </span>
                    </span>
                    <Button
                      className="react-yaml-start-primary-action"
                      color="business"
                      icon={<RiArrowRightLine />}
                      iconPosition="right"
                      variant="primary"
                      onClick={() => {
                        if (!selection.useCase) {
                          setShowUseCaseRequiredError(true);
                        }
                        if (!selection.framework) {
                          setShowFrameworkRequiredError(true);
                        }
                        if (!selection.operationMode) {
                          setShowOperationModeRequiredError(true);
                        }
                        if (!selection.useCase || !selection.framework || !selection.operationMode) {
                          return;
                        }
                        setIsCustomConfiguration(false);
                        setCustomOperationMode(null);
                        setRawYamlText(null);
                        setIsRawYamlDirty(false);
                        setHasYamlBeenValidated(false);
                        setImportedFilename("");
                        setYamlValidationErrors([]);
                        setImportReport(null);
                        setImportUndoState(null);
                        setHighlightedImportPaths([]);
                        setHighlightedYamlPaths([]);
                        setHighlightedYamlLineNumbers([]);
                        setIsEditorStarted(true);
                        setIsYamlPreviewOpen(true);
                      }}
                    >
                      Generate YAML
                    </Button>
                  </article>
                  <article className="react-yaml-start-option">
                    <RiUpload2Line
                      aria-hidden="true"
                      className="react-yaml-start-option-icon"
                    />
                    <span className="react-yaml-start-option-title">Import YAML</span>
                    <span className="react-yaml-start-option-tags react-yaml-import-use-case">
                      <span className="react-yaml-start-option-tag">
                        <span className="react-yaml-start-option-tag-label">Use case:</span>
                        <span className="react-yaml-start-option-tag-value">{importUseCaseLabel}</span>
                      </span>
                    </span>
                    {pendingYamlFile ? (
                      <div className="react-yaml-pending-selection">
                        <div className="react-yaml-pending-file" aria-live="polite">
                          <RiFileCheckLine
                            aria-hidden="true"
                            className="react-yaml-pending-file-icon"
                          />
                          <span className="react-yaml-pending-file-details">
                            <span className="react-yaml-pending-file-name">
                              {pendingYamlFile.name}
                            </span>
                            <span className="react-yaml-pending-file-metadata">
                              {formatLocalFileSize(pendingYamlFile.size)} · {formatLocalFileModified(pendingYamlFile.lastModified)}
                            </span>
                          </span>
                          <span className="react-yaml-pending-file-actions">
                            <Button
                              className="react-yaml-pending-file-replace"
                              icon={<RiArrowLeftRightLine />}
                              iconPosition="left"
                              variant="secondary"
                              onClick={openYamlFilePicker}
                            >
                              Replace
                            </Button>
                            <Button
                              className="react-yaml-pending-file-remove"
                              icon={<RiDeleteBinLine />}
                              iconPosition="left"
                              variant="secondary"
                              onClick={() => setPendingYamlFile(null)}
                            >
                              Remove
                            </Button>
                          </span>
                        </div>
                        <Button
                          className="react-yaml-start-primary-action"
                          color="business"
                          disabled={activeAction === "load"}
                          icon={<RiArrowRightLine />}
                          iconPosition="right"
                          variant="primary"
                          onClick={() => void loadYamlFile(pendingYamlFile)}
                        >
                          Continue
                        </Button>
                      </div>
                    ) : (
                      <div
                        className="react-yaml-drop-zone"
                        data-dragging={isYamlDragActive ? "true" : undefined}
                        role="button"
                        tabIndex={0}
                        onClick={openYamlFilePicker}
                        onDragEnter={(event) => {
                          event.preventDefault();
                          setIsYamlDragActive(true);
                        }}
                        onDragLeave={(event) => {
                          if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
                            setIsYamlDragActive(false);
                          }
                        }}
                        onDragOver={(event) => event.preventDefault()}
                        onDrop={handleYamlDrop}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            openYamlFilePicker();
                          }
                        }}
                      >
                        <RiFileTextLine aria-hidden="true" />
                        <span>Select a YAML file or drag and drop it here</span>
                        <Button
                          className="react-yaml-choose-file-action"
                          icon={<RiFolderOpenLine />}
                          iconPosition="left"
                          variant="secondary"
                          onClick={(event) => {
                            event.stopPropagation();
                            openYamlFilePicker();
                          }}
                        >
                          Choose file
                        </Button>
                      </div>
                    )}
                  </article>
                </div>
              </div>
            )}
          </div>
        </section>
      ) : null}
    </main>
  );
}

function App() {
  const [pathname, setPathname] = useState(() => window.location.pathname);

  useEffect(() => {
    const runId = extractRunIdFromPathname(pathname);
    if (!runId) {
      return;
    }

    const canonicalPath = buildCanonicalRunPath(runId);
    if (pathname !== canonicalPath) {
      window.history.replaceState(null, "", canonicalPath);
      setPathname(canonicalPath);
    }
  }, [pathname]);

  useEffect(() => {
    const handleLocationChange = () => {
      setPathname(window.location.pathname);
    };

    window.addEventListener("popstate", handleLocationChange);
    return () => {
      window.removeEventListener("popstate", handleLocationChange);
    };
  }, []);

  const runId = extractRunIdFromPathname(pathname);
  if (runId) {
    return <RunPage key={runId} runId={runId} />;
  }

  return <YamlEditorPage />;
}

export default App;