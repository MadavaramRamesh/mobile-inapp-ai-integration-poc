import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  LayoutChangeEvent,
  Modal,
  Platform,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import Icon from 'react-native-vector-icons/MaterialIcons';
import { Worklets } from 'react-native-worklets-core';
import {
  Camera,
  runAtTargetFps,
  useCameraDevice,
  useCameraFormat,
  useCameraPermission,
  useFrameProcessor,
} from 'react-native-vision-camera';
import {
  type ChecklistItem,
} from '../constants/modelConfig';
import { UI_TEXT } from '../constants/appText';
import { Colors, styles } from '../styles/appStyles';
import { type Detection } from '../types/yolox';
import {
  createNativeYoloxDetector,
  type NativeYoloxResult,
} from '../utils/nativeYoloxFrameProcessor';
import { BoundingBoxOverlay } from './BoundingBoxOverlay';

type LiveScannerModalProps = {
  visible: boolean;
  modelFileName: string;
  modelClassKeys: string[];
  modelClassThresholds: Record<string, number>;
  checklistItems: ChecklistItem[];
  initialDetectedClasses: Set<string>;
  onStableClassesChange: (detectedClasses: Set<string>) => void;
  onClose: () => void;
};

type ViewportSize = {
  width: number;
  height: number;
};

type MappedDetections = {
  detections: Detection[];
  imageWidth: number;
  imageHeight: number;
};

type NativeStageTimings = {
  preprocessMs: number | null;
  inferenceMs: number | null;
  postprocessMs: number | null;
  totalMs: number | null;
};

type OverlayTrack = {
  id: string;
  classId: number;
  className: string;
  score: number;
  bbox: [number, number, number, number];
  interpolationMs: number;
  lastSeenMs: number;
};

const DETECTION_CONSECUTIVE_FRAMES = 3;
const CAPTURE_INTERVAL_MS = 220;
const NATIVE_TARGET_FPS = 12;

const TRACK_TTL_MS = 250;
const TRACK_CLEANUP_INTERVAL_MS = 80;
const TRACK_MATCH_IOU_THRESHOLD = 0.15;
const TRACK_INTERPOLATION_MIN_MS = 100;
const TRACK_INTERPOLATION_MAX_MS = 200;
const TRACK_INTERPOLATION_DEFAULT_MS = 150;


const EMPTY_NATIVE_TIMINGS: NativeStageTimings = {
  preprocessMs: null,
  inferenceMs: null,
  postprocessMs: null,
  totalMs: null,
};

function getErrorMessage(error: unknown) {
  if (error instanceof Error) {
    return error.message;
  }
  return String(error);
}

function parseNativeDetectionsWorklet(payload: NativeYoloxResult | null): Detection[] {
  'worklet';
  const raw = payload?.detections;
  if (!raw || !Array.isArray(raw)) {
    return [];
  }

  const parsed: Detection[] = [];
  for (let i = 0; i < raw.length; i++) {
    const item = raw[i];
    if (!item || !Array.isArray(item.bbox) || item.bbox.length < 4) {
      continue;
    }
    const x1 = Number(item.bbox[0]);
    const y1 = Number(item.bbox[1]);
    const x2 = Number(item.bbox[2]);
    const y2 = Number(item.bbox[3]);
    const score = Number(item.score);
    const classId = Number(item.classId);
    const className = String(item.className ?? '');

    if (
      !Number.isFinite(x1) ||
      !Number.isFinite(y1) ||
      !Number.isFinite(x2) ||
      !Number.isFinite(y2) ||
      !Number.isFinite(score) ||
      !Number.isFinite(classId) ||
      !className
    ) {
      continue;
    }

    parsed.push({
      bbox: [x1, y1, x2, y2],
      score,
      classId,
      className,
    });
  }

  return parsed;
}

function normalizeDetectionsForViewport(
  detections: Detection[],
  frameWidth: number,
  frameHeight: number,
  viewport: ViewportSize
): MappedDetections {
  const safeFrameWidth = Math.max(1, frameWidth);
  const safeFrameHeight = Math.max(1, frameHeight);
  const viewportPortrait = viewport.height >= viewport.width;
  const frameLandscape = safeFrameWidth > safeFrameHeight;
  const shouldRotate = frameLandscape && viewportPortrait;

  if (!shouldRotate) {
    return {
      detections,
      imageWidth: safeFrameWidth,
      imageHeight: safeFrameHeight,
    };
  }

  const rotated: Detection[] = detections.map(det => {
    const [x1, y1, x2, y2] = det.bbox;
    const rx1 = safeFrameHeight - y2;
    const ry1 = x1;
    const rx2 = safeFrameHeight - y1;
    const ry2 = x2;
    return {
      ...det,
      bbox: [rx1, ry1, rx2, ry2],
    };
  });

  return {
    detections: rotated,
    imageWidth: safeFrameHeight,
    imageHeight: safeFrameWidth,
  };
}

function calculateIou(
  first: [number, number, number, number],
  second: [number, number, number, number]
) {
  const x1 = Math.max(first[0], second[0]);
  const y1 = Math.max(first[1], second[1]);
  const x2 = Math.min(first[2], second[2]);
  const y2 = Math.min(first[3], second[3]);

  const intersection = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (intersection <= 0) {
    return 0;
  }

  const areaFirst = Math.max(0, first[2] - first[0]) * Math.max(0, first[3] - first[1]);
  const areaSecond =
    Math.max(0, second[2] - second[0]) * Math.max(0, second[3] - second[1]);
  const union = areaFirst + areaSecond - intersection;
  return union > 0 ? intersection / union : 0;
}

function formatLiveMs(value: number | null) {
  if (!Number.isFinite(value)) {
    return '--';
  }
  return `${Math.max(0, Math.round(Number(value)))}`;
}

export function LiveScannerModal({
  visible,
  modelFileName,
  modelClassKeys,
  modelClassThresholds,
  checklistItems,
  initialDetectedClasses,
  onStableClassesChange,
  onClose,
}: LiveScannerModalProps) {
  const cameraRef = useRef<Camera | null>(null);
  const { hasPermission, requestPermission } = useCameraPermission();
  const device = useCameraDevice('back');
  const format = useCameraFormat(device, [
    { videoResolution: { width: 1280, height: 720 } },
    { fps: 30 },
  ]);

  const [cameraReady, setCameraReady] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [lastInferenceMs, setLastInferenceMs] = useState<number | null>(null);
  const [viewportSize, setViewportSize] = useState<ViewportSize>({
    width: 1,
    height: 1,
  });
  const [overlayTracks, setOverlayTracks] = useState<OverlayTrack[]>([]);
  const [overlayImageSize, setOverlayImageSize] = useState({
    width: 1,
    height: 1,
  });
  const [stableDetectedClasses, setStableDetectedClasses] = useState<Set<string>>(
    () => new Set(initialDetectedClasses)
  );
  const [liveScanError, setLiveScanError] = useState<string | null>(null);
  const [nativeStageTimings, setNativeStageTimings] = useState<NativeStageTimings>(
    EMPTY_NATIVE_TIMINGS
  );

  const isProcessingRef = useRef(false);
  const latestFrameTimestampRef = useRef(0);
  const lastDetectionAtRef = useRef<number | null>(null);
  const averageDetectionIntervalMsRef = useRef(TRACK_INTERPOLATION_DEFAULT_MS);
  const trackIdCounterRef = useRef(0);
  const tracksRef = useRef<Map<string, OverlayTrack>>(new Map());

  const checklistClassKeys = useMemo(
    () => checklistItems.map(item => item.key),
    [checklistItems]
  );
  const initialDetectedClassesRef = useRef<Set<string>>(initialDetectedClasses);
  const consecutiveCountsRef = useRef<Map<string, number>>(new Map());

  const detectedCount = useMemo(
    () => checklistItems.filter(item => stableDetectedClasses.has(item.key)).length,
    [checklistItems, stableDetectedClasses]
  );

  const isAndroidNativePath = Platform.OS === 'android';

  const nativeDetector = useMemo(() => {
    if (!isAndroidNativePath) {
      return null;
    }
    return createNativeYoloxDetector({
      modelFileName,
      classNames: modelClassKeys,
      classThresholds: modelClassThresholds,
      inputSize: 640,
      confThreshold: 0.05,
      nmsThreshold: 0.45,
      maxDetections: 80,
      outputEncoding: 'auto',
      enableNnapi: true,
    });
  }, [
    isAndroidNativePath,
    modelFileName,
    modelClassKeys,
    modelClassThresholds,
  ]);

  useEffect(() => {
    initialDetectedClassesRef.current = initialDetectedClasses;
  }, [initialDetectedClasses]);

  useEffect(() => {
    if (!visible || hasPermission) {
      return;
    }
    requestPermission().catch(error => {
      console.warn('[LiveScan] Camera permission request failed:', error);
    });
  }, [hasPermission, requestPermission, visible]);

  useEffect(() => {
    if (!visible) {
      return;
    }

    const seededDetectedClasses = new Set(initialDetectedClassesRef.current);
    const seededCounts = new Map<string, number>();
    for (const classKey of checklistClassKeys) {
      seededCounts.set(
        classKey,
        seededDetectedClasses.has(classKey) ? DETECTION_CONSECUTIVE_FRAMES : 0
      );
    }

    consecutiveCountsRef.current = seededCounts;
    isProcessingRef.current = false;
    latestFrameTimestampRef.current = 0;
    lastDetectionAtRef.current = null;
    averageDetectionIntervalMsRef.current = TRACK_INTERPOLATION_DEFAULT_MS;
    trackIdCounterRef.current = 0;
    tracksRef.current.clear();
    setCameraReady(false);
    setIsProcessing(false);
    setLastInferenceMs(null);
    setOverlayTracks([]);
    setOverlayImageSize({ width: 1, height: 1 });
    setStableDetectedClasses(seededDetectedClasses);
    setLiveScanError(null);
    setNativeStageTimings(EMPTY_NATIVE_TIMINGS);
  }, [checklistClassKeys, visible]);

  useEffect(() => {
    if (!visible) {
      return;
    }

    const intervalId = setInterval(() => {
      const nowMs = Date.now();
      const tracks = tracksRef.current;
      let changed = false;
      for (const [trackId, track] of tracks.entries()) {
        if (nowMs - track.lastSeenMs > TRACK_TTL_MS) {
          tracks.delete(trackId);
          changed = true;
        }
      }

      if (!changed) {
        return;
      }

      setOverlayTracks(prev => {
        const nextTracks = Array.from(tracks.values());
        if (prev.length === 0 && nextTracks.length === 0) {
          return prev;
        }
        return nextTracks;
      });
    }, TRACK_CLEANUP_INTERVAL_MS);

    return () => clearInterval(intervalId);
  }, [visible]);

  const handleViewportLayout = useCallback((event: LayoutChangeEvent) => {
    const { width, height } = event.nativeEvent.layout;
    if (width <= 0 || height <= 0) {
      return;
    }
    setViewportSize(prev => {
      if (prev.width === width && prev.height === height) {
        return prev;
      }
      return { width, height };
    });
  }, []);

  const updateStableClasses = useCallback(
    (currentDetections: Detection[]) => {
      const detectedInFrame = new Set(currentDetections.map(d => d.className));
      const counts = consecutiveCountsRef.current;
      let changed = false;

      setStableDetectedClasses(prev => {
        const next = new Set(prev);
        for (const classKey of checklistClassKeys) {
          const wasStable = next.has(classKey);
          let count = counts.get(classKey) || 0;

          if (detectedInFrame.has(classKey)) {
            count = Math.min(count + 1, DETECTION_CONSECUTIVE_FRAMES);
          } else {
            count = Math.max(count - 1, 0);
          }

          counts.set(classKey, count);

          if (!wasStable && count >= DETECTION_CONSECUTIVE_FRAMES) {
            next.add(classKey);
            changed = true;
          } else if (wasStable && count < DETECTION_CONSECUTIVE_FRAMES) {
            next.delete(classKey);
            changed = true;
          }
        }

        if (!changed) {
          return prev;
        }

        setTimeout(() => onStableClassesChange(next), 0);
        return next;
      });
    },
    [checklistClassKeys, onStableClassesChange]
  );

  const handleNativeResultStatus = useCallback(
    (
      preprocessMs: number | null,
      totalMs: number | null,
      inferenceMs: number | null,
      postprocessMs: number | null,
      error: string | null,
      parsedDetections: Detection[],
      frameWidth: number,
      frameHeight: number,
      frameTimestamp: number
    ) => {
      if (!visible) {
        return;
      }

      if (
        Number.isFinite(frameTimestamp) &&
        frameTimestamp < latestFrameTimestampRef.current
      ) {
        return;
      }
      if (Number.isFinite(frameTimestamp)) {
        latestFrameTimestampRef.current = frameTimestamp;
      }

      if (error) {
        setLiveScanError(error);
        tracksRef.current.clear();
        setOverlayTracks([]);
        setOverlayImageSize({ width: 1, height: 1 });
        setNativeStageTimings(EMPTY_NATIVE_TIMINGS);
        return;
      }

      if (Number.isFinite(totalMs)) {
        setLastInferenceMs(Math.max(0, Math.round(Number(totalMs))));
      } else if (Number.isFinite(inferenceMs)) {
        setLastInferenceMs(Math.max(0, Math.round(Number(inferenceMs))));
      } else {
        setLastInferenceMs(null);
      }

      const mapped = normalizeDetectionsForViewport(
        parsedDetections,
        frameWidth,
        frameHeight,
        viewportSize
      );

      const nowMs = Date.now();
      if (lastDetectionAtRef.current !== null) {
        const deltaMs = nowMs - lastDetectionAtRef.current;
        if (Number.isFinite(deltaMs) && deltaMs > 0 && deltaMs < 1_500) {
          averageDetectionIntervalMsRef.current =
            averageDetectionIntervalMsRef.current * 0.7 + deltaMs * 0.3;
        }
      }
      lastDetectionAtRef.current = nowMs;
      const interpolationMs = Math.max(
        TRACK_INTERPOLATION_MIN_MS,
        Math.min(
          TRACK_INTERPOLATION_MAX_MS,
          Math.round(averageDetectionIntervalMsRef.current * 0.9)
        )
      );

      const tracks = tracksRef.current;
      const matchedTrackIds = new Set<string>();

      for (const detection of mapped.detections) {
        let bestTrackId: string | null = null;
        let bestIou = 0;

        for (const [trackId, track] of tracks.entries()) {
          if (matchedTrackIds.has(trackId) || track.className !== detection.className) {
            continue;
          }
          const iou = calculateIou(track.bbox, detection.bbox);
          if (iou > bestIou) {
            bestIou = iou;
            bestTrackId = trackId;
          }
        }

        if (bestTrackId && bestIou >= TRACK_MATCH_IOU_THRESHOLD) {
          const track = tracks.get(bestTrackId);
          if (track) {
            tracks.set(bestTrackId, {
              ...track,
              classId: detection.classId,
              className: detection.className,
              score: detection.score,
              bbox: detection.bbox,
              interpolationMs,
              lastSeenMs: nowMs,
            });
            matchedTrackIds.add(bestTrackId);
          }
          continue;
        }

        // A new detection didn't match any track — camera likely moved or new object.
        // Remove old UNMATCHED tracks of the same class to prevent stale boxes.
        for (const [oldTrackId, oldTrack] of tracks.entries()) {
          if (
            !matchedTrackIds.has(oldTrackId) &&
            oldTrack.className === detection.className
          ) {
            tracks.delete(oldTrackId);
          }
        }

        trackIdCounterRef.current += 1;
        const nextTrackId = `trk_${trackIdCounterRef.current}`;
        tracks.set(nextTrackId, {
          id: nextTrackId,
          classId: detection.classId,
          className: detection.className,
          score: detection.score,
          bbox: detection.bbox,
          interpolationMs,
          lastSeenMs: nowMs,
        });
        matchedTrackIds.add(nextTrackId);
      }

      for (const [trackId, track] of tracks.entries()) {
        if (!matchedTrackIds.has(trackId) && nowMs - track.lastSeenMs > TRACK_TTL_MS) {
          tracks.delete(trackId);
        }
      }

      setLiveScanError(null);
      setOverlayTracks(Array.from(tracks.values()));
      setOverlayImageSize({
        width: mapped.imageWidth,
        height: mapped.imageHeight,
      });
      setNativeStageTimings({
        preprocessMs,
        inferenceMs,
        postprocessMs,
        totalMs,
      });
      updateStableClasses(parsedDetections);
    },
    [updateStableClasses, viewportSize, visible]
  );

  const runNativeResultOnJS = useMemo(
    () => Worklets.createRunOnJS(handleNativeResultStatus),
    [handleNativeResultStatus]
  );

  const nativeFrameProcessor = useFrameProcessor(
    frame => {
      'worklet';
      if (!nativeDetector) {
        return;
      }

      runAtTargetFps(NATIVE_TARGET_FPS, () => {
        'worklet';
        const frameTimestamp = Number(frame.timestamp) || Date.now();
        const result = nativeDetector(frame);

        if (!result || result.error) {
          runNativeResultOnJS(
            null,
            null,
            null,
            null,
            result?.error ?? 'Detector unavailable',
            [],
            frame.width,
            frame.height,
            frameTimestamp
          );
          return;
        }

        const parsedDetections = parseNativeDetectionsWorklet(result).filter(
          detection => detection.score >= 0.05
        );

        const width = Math.max(1, Number(result.frameWidth) || frame.width);
        const height = Math.max(1, Number(result.frameHeight) || frame.height);

        runNativeResultOnJS(
          result.preprocessMs ?? null,
          result.totalMs ?? null,
          result.inferenceMs ?? null,
          result.postprocessMs ?? null,
          null,
          parsedDetections,
          width,
          height,
          frameTimestamp
        );
      });
    },
    [nativeDetector, runNativeResultOnJS]
  );


  // We are fully native now, so no JS fallback.

  const isActivelyDetecting = isAndroidNativePath ? cameraReady : isProcessing;
  const statusText = isActivelyDetecting
    ? UI_TEXT.liveScanStatusDetecting
    : UI_TEXT.liveScanStatusIdle;
  const hasNativeTiming =
    nativeStageTimings.preprocessMs !== null ||
    nativeStageTimings.inferenceMs !== null ||
    nativeStageTimings.postprocessMs !== null ||
    nativeStageTimings.totalMs !== null;
  const nativeTimingsSummary =
    isAndroidNativePath && hasNativeTiming
      ? `P:${formatLiveMs(nativeStageTimings.preprocessMs)} I:${formatLiveMs(nativeStageTimings.inferenceMs)} Po:${formatLiveMs(nativeStageTimings.postprocessMs)} T:${formatLiveMs(nativeStageTimings.totalMs)} ms`
      : null;

  return (
    <Modal
      visible={visible}
      animationType="fade"
      presentationStyle="fullScreen"
      statusBarTranslucent
      onRequestClose={onClose}
    >
      <View style={styles.liveScanRoot}>
        <View style={styles.liveScanCameraLayer} onLayout={handleViewportLayout}>
          {device && hasPermission ? (
            <>
              <Camera
                ref={cameraRef}
                style={StyleSheet.absoluteFill}
                device={device}
                format={format}
                isActive={visible}
                photo
                video
                frameProcessor={isAndroidNativePath ? nativeFrameProcessor : undefined}
                pixelFormat={isAndroidNativePath ? 'yuv' : undefined}
                resizeMode="contain"
                onInitialized={() => {
                  setCameraReady(true);
                  setLiveScanError(null);
                }}
                onError={error => {
                  console.warn('[LiveScan] Camera error:', error);
                  setLiveScanError(error.message);
                }}
              />

              <BoundingBoxOverlay
                tracks={overlayTracks}
                imageWidth={overlayImageSize.width}
                imageHeight={overlayImageSize.height}
                containerWidth={viewportSize.width}
                containerHeight={viewportSize.height}
              />
            </>
          ) : (
            <View style={styles.liveScanFallbackState}>
              <Text style={styles.liveScanFallbackStateText}>
                {hasPermission
                  ? UI_TEXT.liveScanPreparingCamera
                  : UI_TEXT.liveScanCameraPermissionRequired}
              </Text>
            </View>
          )}
        </View>

        <View style={styles.liveScanTopBar}>
          <View style={styles.liveScanStatusPill}>
            {isActivelyDetecting ? (
              <ActivityIndicator size="small" color={Colors.white} />
            ) : (
              <Icon name="flash-on" size={16} color={Colors.white} />
            )}
            <Text style={styles.liveScanStatusPillText}>{statusText}</Text>
            {lastInferenceMs !== null ? (
              <Text style={styles.liveScanStatusMetaText}>{`${lastInferenceMs} ms`}</Text>
            ) : null}
          </View>

          <TouchableOpacity
            style={styles.liveScanStopButton}
            onPress={onClose}
            activeOpacity={0.85}
          >
            <Icon name="close" size={18} color={Colors.white} />
            <Text style={styles.liveScanStopButtonText}>{UI_TEXT.liveScanStopButton}</Text>
          </TouchableOpacity>
        </View>

        <View style={styles.liveScanChecklistOverlay}>
          <View style={styles.liveScanChecklistHeader}>
            <Text style={styles.liveScanChecklistTitle}>{UI_TEXT.liveScanChecklistTitle}</Text>
            <View style={styles.liveScanChecklistCountPill}>
              <Text style={styles.liveScanChecklistCountText}>
                {detectedCount} / {checklistItems.length}
              </Text>
            </View>
          </View>

          <ScrollView
            style={styles.liveScanChecklistScroll}
            contentContainerStyle={styles.liveScanChecklistContent}
            showsVerticalScrollIndicator={false}
          >
            {checklistItems.map(item => {
              const detected = stableDetectedClasses.has(item.key);
              return (
                <View
                  key={item.key}
                  style={[
                    styles.liveScanChecklistRow,
                    detected ? styles.liveScanChecklistRowDetected : null,
                  ]}
                >
                  <Text
                    style={[
                      styles.liveScanChecklistRowLabel,
                      detected ? styles.liveScanChecklistRowLabelDetected : null,
                    ]}
                  >
                    {item.label}
                  </Text>
                  <Icon
                    name={detected ? 'check-circle' : 'radio-button-unchecked'}
                    size={18}
                    color={detected ? Colors.primary : 'rgba(255,255,255,0.8)'}
                  />
                </View>
              );
            })}
          </ScrollView>

          {liveScanError ? (
            <Text style={styles.liveScanErrorText} numberOfLines={2}>
              {liveScanError}
            </Text>
          ) : null}
          {!nativeDetector ? (
            <Text style={styles.liveScanHelperText}>{UI_TEXT.liveScanInitializingModel}</Text>
          ) : null}
          {nativeTimingsSummary ? (
            <Text style={styles.liveScanHelperText}>{nativeTimingsSummary}</Text>
          ) : null}
        </View>
      </View>
    </Modal>
  );
}
