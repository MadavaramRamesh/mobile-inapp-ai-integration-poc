export type ClassDefinition = {
  key: string;
  label: string;
};

export type ChecklistItem = {
  key: string;
  label: string;
};

const DEFAULT_CONFIDENCE_THRESHOLD = 0.2;

export const CLASS_DEFINITIONS: ClassDefinition[] = [
  { key: 'Anti_Lift', label: 'Anti-lift out device' },
  { key: 'Cap', label: 'Anchor hole cap' },
  { key: 'Centering_piece', label: 'Centering piece' },
  { key: 'Joint', label: 'Mitre Joint' },
  { key: 'center_seal_bottom', label: 'Center seal bottom' },
  { key: 'center_seal_top', label: 'Center seal top' },
  { key: 'cover_cap_bottom', label: 'Cover cap' },
  { key: 'drainage_cap', label: 'Drainage cap' },
  { key: 'end_cap', label: 'End cap' },
  { key: 'espag', label: 'Espag' },
  { key: 'handle', label: 'Handle' },
  { key: 'locking_keep', label: 'Locking keep' },
  { key: 'stopper', label: 'Stopper' },
];

export const CLASS_CONFIDENCE_THRESHOLDS: Record<string, number> = {
  Anti_Lift: 0.4,
  Cap: 0.7,
  Centering_piece: 0.25,
  Joint: 0.3,
  center_seal_bottom: 0.3,
  center_seal_top: 0.3,
  cover_cap_bottom: 0.5,
  drainage_cap: 0.3,
  end_cap: 0.75,
  espag: 0.45,
  handle: 0.45,
  locking_keep: 0.4,
  stopper: 0.25,
};

function buildLabelMap(definitions: ReadonlyArray<ClassDefinition>) {
  return definitions.reduce((acc, item) => {
    acc[item.key] = item.label;
    return acc;
  }, {} as Record<string, string>);
}

export const MODEL_CLASS_KEYS = CLASS_DEFINITIONS.map(item => item.key);
export const CLASS_LABELS: Record<string, string> = buildLabelMap(CLASS_DEFINITIONS);
export const MODEL_FILE_NAME = 'new_combined.onnx';

export function getClassThreshold(className: string) {
  return CLASS_CONFIDENCE_THRESHOLDS[className] ?? DEFAULT_CONFIDENCE_THRESHOLD;
}

export function getClassLabel(className: string) {
  return CLASS_LABELS[className] ?? className;
}

export const CHECKLIST_ITEMS: ChecklistItem[] = CLASS_DEFINITIONS.map(item => ({
  key: item.key,
  label: item.label,
}));
