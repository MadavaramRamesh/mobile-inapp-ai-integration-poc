import { VisionCameraProxy, type Frame } from 'react-native-vision-camera';

type PluginOptions = {
  modelFileName: string;
  classNames: string[];
  classThresholds: Record<string, number>;
  inputSize: number;
  confThreshold: number;
  nmsThreshold: number;
  maxDetections: number;
  outputEncoding?: 'auto' | 'raw' | 'decoded';
  enableNnapi?: boolean;
};

export type NativeDetectionPayload = {
  bbox: number[];
  score: number;
  classId: number;
  className: string;
};

export type NativeYoloxResult = {
  detections?: NativeDetectionPayload[];
  frameWidth?: number;
  frameHeight?: number;
  preprocessMs?: number;
  inferenceMs?: number;
  postprocessMs?: number;
  totalMs?: number;
  error?: string;
};

export function createNativeYoloxDetector(options: PluginOptions) {
  let plugin:
    | ReturnType<typeof VisionCameraProxy.initFrameProcessorPlugin>
    | undefined;

  try {
    plugin = VisionCameraProxy.initFrameProcessorPlugin('yoloxDetect', options);
  } catch (error) {
    console.warn('[LiveScan] Failed to initialize native YOLOX frame processor plugin:', error);
    plugin = undefined;
  }

  return (frame: Frame): NativeYoloxResult | null => {
    'worklet';
    if (plugin == null) {
      return null;
    }
    return plugin.call(frame) as NativeYoloxResult;
  };
}
