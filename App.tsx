import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Animated,
  Alert,
  GestureResponderEvent,
  LayoutChangeEvent,
  Permission,
  PermissionsAndroid,
  Platform,
  ScrollView,
  NativeModules,
} from 'react-native';
import RNFS from 'react-native-fs';
import {
  Asset,
  launchCamera,
  launchImageLibrary,
} from 'react-native-image-picker';
import { SafeAreaView } from 'react-native-safe-area-context';
import { AnnotatedPreviewCard } from './src/components/AnnotatedPreviewCard';
import { AppHeader } from './src/components/AppHeader';
import { ChecklistCard } from './src/components/ChecklistCard';
import { DetectionResultsCard } from './src/components/DetectionResultsCard';
import { GlobalLoadingOverlay } from './src/components/GlobalLoadingOverlay';
import { ImageSourceCard } from './src/components/ImageSourceCard';
import { LiveScannerModal } from './src/components/LiveScannerModal';
import { ModelInfoModal } from './src/components/ModelInfoModal';
import { PreviewFullscreenModal } from './src/components/PreviewFullscreenModal';
import { type Detection } from './src/types/yolox';
import {
  buildAnnotatedImageFromDetections,
} from './src/utils/previewAndAnnotation';
import {
  ALERT_TEXT,
  PROCESSING_STAGES,
} from './src/constants/appText';
import {
  CHECKLIST_ITEMS,
  CLASS_CONFIDENCE_THRESHOLDS,
  MODEL_CLASS_KEYS,
  MODEL_FILE_NAME,
  getClassThreshold,
} from './src/constants/modelConfig';
import { styles } from './src/styles/appStyles';
import {
  getPathExtension,
  resolveDisplayAndProcessingUri,
  stripFileScheme,
} from './src/utils/appImageUtils';

type SourceType = 'camera' | 'gallery' | null;

type DetectionTimings = {
  preprocessMs: number | null;
  inferenceMs: number | null;
  postprocessMs: number | null;
  annotateMs: number | null;
  overheadMs: number | null;
  totalMs: number | null;
};

type ProcessedImage = {
  id: string;
  uri: string;
  sourceType: SourceType;
  requestedClassKey?: string;
  allDetections: Detection[];
  timings: DetectionTimings;
};

const EMPTY_DETECTION_TIMINGS: DetectionTimings = {
  preprocessMs: null,
  inferenceMs: null,
  postprocessMs: null,
  annotateMs: null,
  overheadMs: null,
  totalMs: null,
};

const PICKER_MAX_DIMENSION = 1280;
const FULLSCREEN_MIN_SCALE = 1;
const FULLSCREEN_MAX_SCALE = 4;
const FULLSCREEN_LONG_PRESS_MS = 280;
const FULLSCREEN_MOVE_TOLERANCE = 8;
const BASE_IMAGE_PICKER_OPTIONS = {
  mediaType: 'photo' as const,
  quality: 0.9 as const,
  includeBase64: false,
  maxWidth: PICKER_MAX_DIMENSION,
  maxHeight: PICKER_MAX_DIMENSION,
};

type TouchPoint = { pageX: number; pageY: number };

function getTouchDistance(touches: ReadonlyArray<TouchPoint>) {
  if (touches.length < 2) {
    return 0;
  }
  const dx = touches[0].pageX - touches[1].pageX;
  const dy = touches[0].pageY - touches[1].pageY;
  return Math.hypot(dx, dy);
}

function getTouchCenter(touches: ReadonlyArray<TouchPoint>) {
  if (touches.length < 2) {
    return { x: 0, y: 0 };
  }
  return {
    x: (touches[0].pageX + touches[1].pageX) / 2,
    y: (touches[0].pageY + touches[1].pageY) / 2,
  };
}

function clampFloat(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function getEventTouches(event: GestureResponderEvent) {
  const nativeEvent = event.nativeEvent as {
    touches?: ReadonlyArray<TouchPoint>;
    changedTouches?: ReadonlyArray<TouchPoint>;
  };
  if (nativeEvent.touches && nativeEvent.touches.length > 0) {
    return nativeEvent.touches;
  }
  if (nativeEvent.changedTouches && nativeEvent.changedTouches.length > 0) {
    return nativeEvent.changedTouches;
  }
  return [];
}

function App(): React.JSX.Element {
  const [modelLoaded] = useState(true);
  const [loading, setLoading] = useState(false);
  const [processingStage, setProcessingStage] = useState('');


  const [processedImages, setProcessedImages] = useState<ProcessedImage[]>([]);
  const [selectedImageIndex, setSelectedImageIndex] = useState(0);
  const [checklistDetectedClasses, setChecklistDetectedClasses] = useState<Set<string>>(
    () => new Set()
  );

  const [isAnnotatingPreview, setIsAnnotatingPreview] = useState(false);
  const [isPreviewFullscreenVisible, setIsPreviewFullscreenVisible] = useState(false);
  const [isPreviewActionsVisible, setIsPreviewActionsVisible] = useState(false);
  const [isSavingPreviewImage, setIsSavingPreviewImage] = useState(false);
  const [fullscreenViewport, setFullscreenViewport] = useState({
    width: 1,
    height: 1,
  });
  const [isResultMetaExpanded, setIsResultMetaExpanded] = useState(false);
  const [modelShapeInfo, setModelShapeInfo] = useState<string | null>(null);
  const [isModelInfoVisible, setIsModelInfoVisible] = useState(false);
  const [isLiveScannerVisible, setIsLiveScannerVisible] = useState(false);

  const fullscreenScale = useRef(new Animated.Value(1)).current;
  const fullscreenTranslateX = useRef(new Animated.Value(0)).current;
  const fullscreenTranslateY = useRef(new Animated.Value(0)).current;
  const fullscreenLongPressTimerRef = useRef<ReturnType<typeof setTimeout> | null>(
    null
  );
  const fullscreenGestureRef = useRef({
    scale: 1,
    translateX: 0,
    translateY: 0,
    pinchStartDistance: 0,
    pinchStartScale: 1,
    pinchStartCenterX: 0,
    pinchStartCenterY: 0,
    pinchStartTranslateX: 0,
    pinchStartTranslateY: 0,
    isPinching: false,
    isPanning: false,
    panStartX: 0,
    panStartY: 0,
    panStartTranslateX: 0,
    panStartTranslateY: 0,
    tapStartX: 0,
    tapStartY: 0,
    tapMoved: false,
  });
  const clearFullscreenLongPressTimer = () => {
    if (fullscreenLongPressTimerRef.current) {
      clearTimeout(fullscreenLongPressTimerRef.current);
      fullscreenLongPressTimerRef.current = null;
    }
  };

  const applyFullscreenTransform = (
    nextScale: number,
    nextTranslateX: number,
    nextTranslateY: number
  ) => {
    const clampedScale = clampFloat(
      nextScale,
      FULLSCREEN_MIN_SCALE,
      FULLSCREEN_MAX_SCALE
    );
    const maxTranslateX =
      clampedScale <= FULLSCREEN_MIN_SCALE
        ? 0
        : ((clampedScale - 1) * Math.max(1, fullscreenViewport.width)) / 2;
    const maxTranslateY =
      clampedScale <= FULLSCREEN_MIN_SCALE
        ? 0
        : ((clampedScale - 1) * Math.max(1, fullscreenViewport.height)) / 2;
    const clampedTranslateX = clampFloat(
      nextTranslateX,
      -maxTranslateX,
      maxTranslateX
    );
    const clampedTranslateY = clampFloat(
      nextTranslateY,
      -maxTranslateY,
      maxTranslateY
    );

    fullscreenGestureRef.current.scale = clampedScale;
    fullscreenGestureRef.current.translateX = clampedTranslateX;
    fullscreenGestureRef.current.translateY = clampedTranslateY;
    fullscreenScale.setValue(clampedScale);
    fullscreenTranslateX.setValue(clampedTranslateX);
    fullscreenTranslateY.setValue(clampedTranslateY);
  };

  const resetFullscreenTransform = (animated: boolean) => {
    clearFullscreenLongPressTimer();
    const resetValues = () => {
      fullscreenGestureRef.current.scale = 1;
      fullscreenGestureRef.current.translateX = 0;
      fullscreenGestureRef.current.translateY = 0;
      fullscreenGestureRef.current.isPinching = false;
      fullscreenGestureRef.current.isPanning = false;
    };

    if (animated) {
      resetValues();
      Animated.parallel([
        Animated.timing(fullscreenScale, {
          toValue: 1,
          duration: 140,
          useNativeDriver: true,
        }),
        Animated.timing(fullscreenTranslateX, {
          toValue: 0,
          duration: 140,
          useNativeDriver: true,
        }),
        Animated.timing(fullscreenTranslateY, {
          toValue: 0,
          duration: 140,
          useNativeDriver: true,
        }),
      ]).start();
      return;
    }

    resetValues();
    fullscreenScale.setValue(1);
    fullscreenTranslateX.setValue(0);
    fullscreenTranslateY.setValue(0);
  };

  const onFullscreenImageLayout = (event: LayoutChangeEvent) => {
    setFullscreenViewport({
      width: event.nativeEvent.layout.width,
      height: event.nativeEvent.layout.height,
    });
  };

  const onFullscreenResponderGrant = (event: GestureResponderEvent) => {
    const touches = getEventTouches(event);
    const gesture = fullscreenGestureRef.current;
    gesture.tapMoved = false;

    if (touches.length >= 2) {
      clearFullscreenLongPressTimer();
      gesture.isPinching = true;
      gesture.isPanning = false;
      gesture.pinchStartDistance = Math.max(1, getTouchDistance(touches));
      gesture.pinchStartScale = gesture.scale;
      const center = getTouchCenter(touches);
      gesture.pinchStartCenterX = center.x;
      gesture.pinchStartCenterY = center.y;
      gesture.pinchStartTranslateX = gesture.translateX;
      gesture.pinchStartTranslateY = gesture.translateY;
      return;
    }

    if (touches.length === 1) {
      const touch = touches[0];
      gesture.tapStartX = touch.pageX;
      gesture.tapStartY = touch.pageY;
      gesture.isPinching = false;
      gesture.isPanning = false;
      clearFullscreenLongPressTimer();
      fullscreenLongPressTimerRef.current = setTimeout(() => {
        setIsPreviewActionsVisible(true);
      }, FULLSCREEN_LONG_PRESS_MS);
    }
  };

  const onFullscreenResponderMove = (event: GestureResponderEvent) => {
    const touches = getEventTouches(event);
    const gesture = fullscreenGestureRef.current;

    if (touches.length >= 2) {
      clearFullscreenLongPressTimer();
      gesture.tapMoved = true;
      gesture.isPanning = false;
      if (!gesture.isPinching) {
        gesture.isPinching = true;
        gesture.pinchStartDistance = Math.max(1, getTouchDistance(touches));
        gesture.pinchStartScale = gesture.scale;
        const center = getTouchCenter(touches);
        gesture.pinchStartCenterX = center.x;
        gesture.pinchStartCenterY = center.y;
        gesture.pinchStartTranslateX = gesture.translateX;
        gesture.pinchStartTranslateY = gesture.translateY;
      }

      const distance = Math.max(1, getTouchDistance(touches));
      const center = getTouchCenter(touches);
      const nextScale =
        gesture.pinchStartScale * (distance / gesture.pinchStartDistance);
      const nextTranslateX =
        gesture.pinchStartTranslateX + (center.x - gesture.pinchStartCenterX);
      const nextTranslateY =
        gesture.pinchStartTranslateY + (center.y - gesture.pinchStartCenterY);
      applyFullscreenTransform(nextScale, nextTranslateX, nextTranslateY);
      return;
    }

    if (touches.length === 1) {
      const touch = touches[0];
      const movedX = Math.abs(touch.pageX - gesture.tapStartX);
      const movedY = Math.abs(touch.pageY - gesture.tapStartY);
      if (movedX > FULLSCREEN_MOVE_TOLERANCE || movedY > FULLSCREEN_MOVE_TOLERANCE) {
        gesture.tapMoved = true;
        clearFullscreenLongPressTimer();
      }

      if (gesture.scale > FULLSCREEN_MIN_SCALE + 0.01) {
        clearFullscreenLongPressTimer();
        if (!gesture.isPanning) {
          gesture.isPanning = true;
          gesture.panStartX = touch.pageX;
          gesture.panStartY = touch.pageY;
          gesture.panStartTranslateX = gesture.translateX;
          gesture.panStartTranslateY = gesture.translateY;
        }
        const nextTranslateX =
          gesture.panStartTranslateX + (touch.pageX - gesture.panStartX);
        const nextTranslateY =
          gesture.panStartTranslateY + (touch.pageY - gesture.panStartY);
        applyFullscreenTransform(gesture.scale, nextTranslateX, nextTranslateY);
      }
      return;
    }

    clearFullscreenLongPressTimer();
  };

  const onFullscreenResponderRelease = () => {
    clearFullscreenLongPressTimer();
    const gesture = fullscreenGestureRef.current;
    gesture.isPinching = false;
    gesture.isPanning = false;
    if (gesture.scale <= FULLSCREEN_MIN_SCALE + 0.01) {
      resetFullscreenTransform(true);
    }
  };

  const onFullscreenResponderTerminate = () => {
    clearFullscreenLongPressTimer();
    const gesture = fullscreenGestureRef.current;
    gesture.isPinching = false;
    gesture.isPanning = false;
  };

  useEffect(() => {
    return () => {
      if (fullscreenLongPressTimerRef.current) {
        clearTimeout(fullscreenLongPressTimerRef.current);
        fullscreenLongPressTimerRef.current = null;
      }
    };
  }, []);

  const selectedProcessedImage = useMemo(() => {
    if (processedImages.length === 0) {
      return null;
    }
    const safeIndex = Math.min(selectedImageIndex, processedImages.length - 1);
    return processedImages[safeIndex] || null;
  }, [processedImages, selectedImageIndex]);

  const selectedImageUri = selectedProcessedImage?.uri ?? null;

  const selectedDetectionTimings =
    selectedProcessedImage?.timings || EMPTY_DETECTION_TIMINGS;

  const detectionRows = useMemo(
    () =>
      (selectedProcessedImage?.allDetections || [])
        .map(det => {
          const threshold = getClassThreshold(det.className);
          return {
            className: det.className,
            score: det.score,
            passed: det.score >= threshold,
          };
        })
        .sort((a, b) => {
          if (a.passed !== b.passed) {
            return a.passed ? -1 : 1;
          }
          return b.score - a.score;
        }),
    [selectedProcessedImage]
  );

  const startGlobalProcessing = (stage: string) => {
    setLoading(true);
    setProcessingStage(stage);
  };

  const stopGlobalProcessing = () => {
    setLoading(false);
    setProcessingStage('');
  };

  const resetInferenceResults = () => {
    setProcessedImages([]);
    setSelectedImageIndex(0);
    setChecklistDetectedClasses(new Set());
    setIsResultMetaExpanded(false);
    setIsPreviewFullscreenVisible(false);
    setIsPreviewActionsVisible(false);
    setIsAnnotatingPreview(false);
  };



  const requestAndroidPermission = async (permission: Permission) => {
    if (Platform.OS !== 'android') {
      return true;
    }
    const result = await PermissionsAndroid.request(permission);
    return result === PermissionsAndroid.RESULTS.GRANTED;
  };


  const processImage = async (params: {
    processingUri: string;
    displayUri: string;
    sourceType: SourceType;
    requestedClassKey?: string;
    isGlobalUpload: boolean;
  }) => {
    const {
      processingUri,
      displayUri,
      sourceType,
      requestedClassKey,
      isGlobalUpload,
    } = params;


    if (isGlobalUpload) {
      resetInferenceResults();
    }

    const pipelineStart = Date.now();
    startGlobalProcessing(PROCESSING_STAGES.preprocess);
    setIsAnnotatingPreview(false);

    let preprocessMs = 0;
    let inferenceMs = 0;
    let postprocessMs = 0;
    let annotateMs = 0;
    let parsedAllDetections: Detection[] = [];
    let passedDetections: Detection[] = [];
    let imageId = '';

    try {
      setProcessingStage(PROCESSING_STAGES.inference);
      
      console.log('[ImageProcessor] Calling NativeModules.YoloxImageProcessor.processImage...', processingUri);
      const results = await NativeModules.YoloxImageProcessor.processImage(processingUri, {
        modelFileName: MODEL_FILE_NAME,
        inputSize: 640,
        confThreshold: 0.01,
        nmsThreshold: 0.45,
        maxDetections: 200,
        classNames: MODEL_CLASS_KEYS,
        classThresholds: CLASS_CONFIDENCE_THRESHOLDS,
      });
      console.log('[ImageProcessor] Native processImage completed successfully.');

      preprocessMs = results.preprocessMs;
      inferenceMs = results.inferenceMs;
      postprocessMs = results.postprocessMs;

      parsedAllDetections = results.detections as Detection[];
      passedDetections = parsedAllDetections.filter(
        det => det.score >= getClassThreshold(det.className)
      );

      setModelShapeInfo(`Native Inference [1 x 3 x 640 x 640]`);


      console.log(
        '[Detection] all:',
        parsedAllDetections.length,
        'passed:',
        passedDetections.length
      );

      const detectedClassKeys = Array.from(
        new Set(passedDetections.map(det => det.className))
      );
      setChecklistDetectedClasses(prev => {
        const next = new Set(prev);
        for (const classKey of detectedClassKeys) {
          next.add(classKey);
        }
        return next;
      });

      const firstStageTotalMs = Date.now() - pipelineStart;
      const firstStageKnownMs = preprocessMs + inferenceMs + postprocessMs;
      const firstStageOverheadMs = Math.max(0, firstStageTotalMs - firstStageKnownMs);

      imageId = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
      const newProcessedImage: ProcessedImage = {
        id: imageId,
        uri: displayUri,
        sourceType,
        requestedClassKey,
        allDetections: parsedAllDetections,
        timings: {
          preprocessMs,
          inferenceMs,
          postprocessMs,
          annotateMs: 0,
          overheadMs: firstStageOverheadMs,
          totalMs: firstStageTotalMs,
        },
      };

      const nextSelectedIndex = isGlobalUpload ? 0 : processedImages.length;
      setProcessedImages(prev => [...prev, newProcessedImage]);
      setSelectedImageIndex(nextSelectedIndex);

      stopGlobalProcessing();
      await new Promise<void>(resolve => setTimeout(() => resolve(), 0));
    } catch (error) {
      console.error('Inference error:', error);
      Alert.alert(ALERT_TEXT.inferenceErrorTitle, String(error));
      stopGlobalProcessing();
      setIsAnnotatingPreview(false);
      return;
    }

    if (passedDetections.length > 0) {
      setIsAnnotatingPreview(true);
      try {
        const annotateStart = Date.now();
        const annotatedUri = await buildAnnotatedImageFromDetections(
          processingUri,
          passedDetections
        );
        annotateMs = Date.now() - annotateStart;

        setProcessedImages(prev =>
          prev.map(item => {
            if (item.id !== imageId) {
              return item;
            }
            const totalMs = Date.now() - pipelineStart;
            const knownMs =
              preprocessMs + inferenceMs + postprocessMs + annotateMs;
            const overheadMs = Math.max(0, totalMs - knownMs);
            return {
              ...item,
              uri: annotatedUri || item.uri,
              timings: {
                ...item.timings,
                annotateMs,
                overheadMs,
                totalMs,
              },
            };
          })
        );
      } catch (error) {
        console.warn('[Image] Post-processing/annotation failed:', error);
      } finally {
        setIsAnnotatingPreview(false);
      }
    } else {
      setProcessedImages(prev =>
        prev.map(item => {
          if (item.id !== imageId) {
            return item;
          }
          const totalMs = Date.now() - pipelineStart;
          const knownMs = preprocessMs + inferenceMs + postprocessMs;
          const overheadMs = Math.max(0, totalMs - knownMs);
          return {
            ...item,
            isAnnotating: false,
            timings: {
              ...item.timings,
              annotateMs: 0,
              overheadMs,
              totalMs,
            },
          };
        })
      );
    }
  };

  const onImageSelected = (
    asset: Asset | undefined,
    source: SourceType,
    options: {
      requestedClassKey?: string;
      isGlobalUpload: boolean;
    }
  ) => {
    if (!asset?.uri) {
      return;
    }

    const { displayUri, processingUri } = resolveDisplayAndProcessingUri(asset);
    console.log('[Image] Selected asset uri:', asset.uri);
    if (asset.originalPath) {
      console.log('[Image] Selected originalPath:', asset.originalPath);
    }
    if (asset.base64) {
      console.log('[Image] Asset base64 length:', asset.base64.length);
    }
    console.log('[Image] Display uri:', displayUri);
    console.log('[Image] Processing uri:', processingUri);

    setIsResultMetaExpanded(false);
    setIsPreviewActionsVisible(false);
    setIsPreviewFullscreenVisible(false);

    processImage({
      processingUri,
      displayUri,
      sourceType: source,
      requestedClassKey: options.requestedClassKey,
      isGlobalUpload: options.isGlobalUpload,
    }).catch(error => {
      console.error('Process image error:', error);
    });
  };

  const requestCameraPermission = async () => {
    return requestAndroidPermission(PermissionsAndroid.PERMISSIONS.CAMERA);
  };

  const handleCamera = async () => {
    const hasPermission = await requestCameraPermission();
    if (!hasPermission) {
      Alert.alert(ALERT_TEXT.permissionDeniedTitle, ALERT_TEXT.cameraPermissionMessage);
      return;
    }

    launchCamera(
      {
        ...BASE_IMAGE_PICKER_OPTIONS,
        saveToPhotos: false,
      },
      response => {
        if (response.didCancel) {
          return;
        }
        if (response.errorCode) {
          Alert.alert(
            ALERT_TEXT.cameraErrorTitle,
            response.errorMessage || response.errorCode
          );
          return;
        }
        const asset = response.assets?.[0];
        onImageSelected(asset, 'camera', {
          isGlobalUpload: true,
        });
      }
    );
  };

  const handleGallery = () => {
    launchImageLibrary(
      {
        ...BASE_IMAGE_PICKER_OPTIONS,
        selectionLimit: 1,
      },
      response => {
        if (response.didCancel) {
          return;
        }
        if (response.errorCode) {
          Alert.alert(
            ALERT_TEXT.galleryErrorTitle,
            response.errorMessage || response.errorCode
          );
          return;
        }
        const asset = response.assets?.[0];
        onImageSelected(asset, 'gallery', {
          isGlobalUpload: true,
        });
      }
    );
  };

  const handleLiveScan = async () => {
    const hasPermission = await requestCameraPermission();
    if (!hasPermission) {
      Alert.alert(ALERT_TEXT.permissionDeniedTitle, ALERT_TEXT.cameraPermissionMessage);
      return;
    }
    resetInferenceResults();
    setIsLiveScannerVisible(true);
  };

  const handleChecklistCamera = async (classKey: string) => {
    const hasPermission = await requestCameraPermission();
    if (!hasPermission) {
      Alert.alert(ALERT_TEXT.permissionDeniedTitle, ALERT_TEXT.cameraPermissionMessage);
      return;
    }

    launchCamera(
      {
        ...BASE_IMAGE_PICKER_OPTIONS,
        saveToPhotos: false,
      },
      response => {
        if (response.didCancel) {
          return;
        }
        if (response.errorCode) {
          Alert.alert(
            ALERT_TEXT.cameraErrorTitle,
            response.errorMessage || response.errorCode
          );
          return;
        }
        const asset = response.assets?.[0];
        onImageSelected(asset, 'camera', {
          requestedClassKey: classKey,
          isGlobalUpload: false,
        });
      }
    );
  };

  const handleChecklistGallery = (classKey: string) => {
    launchImageLibrary(
      {
        ...BASE_IMAGE_PICKER_OPTIONS,
        selectionLimit: 1,
      },
      response => {
        if (response.didCancel) {
          return;
        }
        if (response.errorCode) {
          Alert.alert(
            ALERT_TEXT.galleryErrorTitle,
            response.errorMessage || response.errorCode
          );
          return;
        }
        const asset = response.assets?.[0];
        onImageSelected(asset, 'gallery', {
          requestedClassKey: classKey,
          isGlobalUpload: false,
        });
      }
    );
  };

  const requestDownloadPermission = async () => {
    if (Platform.OS !== 'android' || Platform.Version >= 29) {
      return true;
    }
    return requestAndroidPermission(
      PermissionsAndroid.PERMISSIONS.WRITE_EXTERNAL_STORAGE
    );
  };

  const handleSavePreviewToDownloads = async () => {
    if (!selectedImageUri) {
      return;
    }

    const hasPermission = await requestDownloadPermission();
    if (!hasPermission) {
      Alert.alert(ALERT_TEXT.permissionDeniedTitle, ALERT_TEXT.storagePermissionMessage);
      return;
    }

    const sourcePath = stripFileScheme(selectedImageUri);
    if (!sourcePath.startsWith('/')) {
      Alert.alert(
        ALERT_TEXT.saveFailedTitle,
        ALERT_TEXT.saveFailedMessage
      );
      return;
    }

    const ext = getPathExtension(sourcePath);
    const targetPath = `${RNFS.DownloadDirectoryPath}/schueco_annotated_${Date.now()}.${ext}`;

    setIsSavingPreviewImage(true);
    try {
      await RNFS.copyFile(sourcePath, targetPath);
      try {
        await RNFS.scanFile(targetPath);
      } catch (scanError) {
        console.warn('[Image] Media scan failed:', scanError);
      }
      Alert.alert(
        ALERT_TEXT.downloadedTitle,
        `${ALERT_TEXT.downloadedPathPrefix}${targetPath}`
      );
      setIsPreviewActionsVisible(false);
    } catch (error) {
      console.error('[Image] Download failed:', error);
      Alert.alert(ALERT_TEXT.downloadFailedTitle, String(error));
    } finally {
      setIsSavingPreviewImage(false);
    }
  };

  const openPreviewFullscreen = () => {
    if (!selectedImageUri) {
      return;
    }
    resetFullscreenTransform(false);
    setIsPreviewActionsVisible(false);
    setIsPreviewFullscreenVisible(true);
  };

  const closePreviewFullscreen = () => {
    resetFullscreenTransform(false);
    setIsPreviewFullscreenVisible(false);
    setIsPreviewActionsVisible(false);
  };

  const handleSelectImage = (index: number) => {
    setSelectedImageIndex(index);
  };

  const handleFullscreen = (index: number) => {
    setSelectedImageIndex(index);
    openPreviewFullscreen();
  };

  const handleLiveScanStableClassesChange = (stableDetected: Set<string>) => {
    if (stableDetected.size === 0) {
      return;
    }
    setChecklistDetectedClasses(prev => {
      let changed = false;
      const next = new Set(prev);
      for (const classKey of stableDetected) {
        if (!next.has(classKey)) {
          next.add(classKey);
          changed = true;
        }
      }
      return changed ? next : prev;
    });
  };

  return (
    <SafeAreaView style={styles.container}>
      <AppHeader onPressInfo={() => setIsModelInfoVisible(true)} />

      <ScrollView contentContainerStyle={styles.scrollContent}>
        <ImageSourceCard
          disabled={loading || !modelLoaded || isAnnotatingPreview}
          onPressCamera={handleCamera}
          onPressGallery={handleGallery}
          onPressLiveScan={handleLiveScan}
        />

        <AnnotatedPreviewCard
          images={processedImages}
          selectedIndex={selectedImageIndex}
          isAnnotatingPreview={isAnnotatingPreview}
          onSelectImage={handleSelectImage}
          onFullscreen={handleFullscreen}
        />

        <ChecklistCard
          items={CHECKLIST_ITEMS}
          detectedClasses={checklistDetectedClasses}
          disabled={loading || !modelLoaded || isAnnotatingPreview}
          onPressCamera={handleChecklistCamera}
          onPressGallery={handleChecklistGallery}
        />

        {processedImages.length > 0 ? (
          <DetectionResultsCard
            detectionRows={detectionRows}
            detectionTimings={selectedDetectionTimings}
            isMetaExpanded={isResultMetaExpanded}
            onToggleMeta={() => setIsResultMetaExpanded(prev => !prev)}
          />
        ) : null}
      </ScrollView>

      <ModelInfoModal
        visible={isModelInfoVisible}
        modelLoaded={modelLoaded}
        modelLabel="Model (13 Classes)"
        modelFileName={MODEL_FILE_NAME}
        modelClassKeys={MODEL_CLASS_KEYS}
        modelShapeInfo={modelShapeInfo}
        onClose={() => setIsModelInfoVisible(false)}
      />

      <PreviewFullscreenModal
        visible={isPreviewFullscreenVisible}
        imageUri={selectedImageUri}
        isPreviewActionsVisible={isPreviewActionsVisible}
        isSavingPreviewImage={isSavingPreviewImage}
        fullscreenScale={fullscreenScale}
        fullscreenTranslateX={fullscreenTranslateX}
        fullscreenTranslateY={fullscreenTranslateY}
        onClose={closePreviewFullscreen}
        onImageLayout={onFullscreenImageLayout}
        onTouchStart={onFullscreenResponderGrant}
        onTouchMove={onFullscreenResponderMove}
        onTouchEnd={onFullscreenResponderRelease}
        onTouchCancel={onFullscreenResponderTerminate}
        onSavePreview={handleSavePreviewToDownloads}
        onHideActions={() => setIsPreviewActionsVisible(false)}
      />

      <LiveScannerModal
        visible={isLiveScannerVisible}
        modelFileName={MODEL_FILE_NAME}
        modelClassKeys={MODEL_CLASS_KEYS}
        modelClassThresholds={CLASS_CONFIDENCE_THRESHOLDS}
        checklistItems={CHECKLIST_ITEMS}
        initialDetectedClasses={checklistDetectedClasses}
        onStableClassesChange={handleLiveScanStableClassesChange}
        onClose={() => setIsLiveScannerVisible(false)}
      />

      <GlobalLoadingOverlay
        loading={loading}
        processingStage={processingStage}
      />
    </SafeAreaView>
  );
}


export default App;
