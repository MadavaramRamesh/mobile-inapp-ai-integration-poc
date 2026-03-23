import React from 'react';
import { StyleSheet, Text, View } from 'react-native';
import Animated, {
  Easing,
  useAnimatedStyle,
  useSharedValue,
  withTiming,
} from 'react-native-reanimated';

type OverlayTrack = {
  id: string;
  classId: number;
  className: string;
  score: number;
  bbox: [number, number, number, number];
  interpolationMs: number;
};

type BoundingBoxOverlayProps = {
  tracks: OverlayTrack[];
  imageWidth: number;
  imageHeight: number;
  containerWidth: number;
  containerHeight: number;
};

const BOX_COLORS = [
  '#79B928',
  '#1E6CD2',
  '#DC6A0C',
  '#EF4444',
  '#007AFF',
  '#A855F7',
  '#0EA5E9',
  '#FB7185',
];

function getColor(classId: number) {
  return BOX_COLORS[Math.abs(classId) % BOX_COLORS.length];
}

function clamp(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, value));
}

function toScreenRect(
  bbox: [number, number, number, number],
  scale: number,
  offsetX: number,
  offsetY: number,
  containerHeight: number
) {
  const [x1, y1, x2, y2] = bbox;
  const left = x1 * scale + offsetX;
  const top = y1 * scale + offsetY;
  const width = Math.max(0, (x2 - x1) * scale);
  const height = Math.max(0, (y2 - y1) * scale);
  const labelTop = clamp(top - 22, 0, containerHeight - 22);
  return { left, top, width, height, labelTop };
}

function AnimatedTrackBox({
  classId,
  className,
  score,
  bbox,
  interpolationMs,
  scale,
  offsetX,
  offsetY,
  containerWidth,
  containerHeight,
}: {
  classId: number;
  className: string;
  score: number;
  bbox: [number, number, number, number];
  interpolationMs: number;
  scale: number;
  offsetX: number;
  offsetY: number;
  containerWidth: number;
  containerHeight: number;
}) {
  const initialRect = toScreenRect(bbox, scale, offsetX, offsetY, containerHeight);
  const left = useSharedValue(initialRect.left);
  const top = useSharedValue(initialRect.top);
  const width = useSharedValue(initialRect.width);
  const height = useSharedValue(initialRect.height);
  const labelTop = useSharedValue(initialRect.labelTop);

  React.useEffect(() => {
    const nextRect = toScreenRect(bbox, scale, offsetX, offsetY, containerHeight);

    // If the box jumped a large distance it means the camera moved significantly.
    // In that case snap instantly (duration=0) instead of smoothly sliding to the
    // wrong position and then catching up — which feels "sticky".
    const deltaLeft = Math.abs(nextRect.left - left.value);
    const deltaTop = Math.abs(nextRect.top - top.value);
    const snapThresholdX = containerWidth * 0.12;
    const snapThresholdY = containerHeight * 0.12;
    const didJump = deltaLeft > snapThresholdX || deltaTop > snapThresholdY;

    const duration = didJump ? 0 : clamp(Math.round(interpolationMs), 60, 180);
    const config = { duration, easing: Easing.linear };

    left.value = withTiming(nextRect.left, config);
    top.value = withTiming(nextRect.top, config);
    width.value = withTiming(nextRect.width, config);
    height.value = withTiming(nextRect.height, config);
    labelTop.value = withTiming(nextRect.labelTop, config);
  }, [
    bbox,
    containerHeight,
    containerWidth,
    interpolationMs,
    labelTop,
    left,
    offsetX,
    offsetY,
    scale,
    top,
    width,
    height,
  ]);


  const animatedBoxStyle = useAnimatedStyle(() => ({
    left: left.value,
    top: top.value,
    width: width.value,
    height: height.value,
  }));

  const animatedLabelStyle = useAnimatedStyle(() => ({
    left: left.value,
    top: labelTop.value,
  }));

  const color = getColor(classId);
  const label = `${className} ${(score * 100).toFixed(1)}%`;

  return (
    <>
      <Animated.View style={[styles.box, animatedBoxStyle, { borderColor: color }]} />
      <Animated.View
        style={[
          styles.labelContainer,
          animatedLabelStyle,
          { backgroundColor: color },
        ]}
      >
        <Text style={styles.labelText}>{label}</Text>
      </Animated.View>
    </>
  );
}

export function BoundingBoxOverlay({
  tracks,
  imageWidth,
  imageHeight,
  containerWidth,
  containerHeight,
}: BoundingBoxOverlayProps) {
  if (
    containerWidth <= 1 ||
    containerHeight <= 1 ||
    imageWidth <= 1 ||
    imageHeight <= 1 ||
    tracks.length === 0
  ) {
    return null;
  }

  const imageAspect = imageWidth / imageHeight;
  const containerAspect = containerWidth / containerHeight;

  let scale = 1;
  let offsetX = 0;
  let offsetY = 0;

  if (imageAspect > containerAspect) {
    scale = containerWidth / imageWidth;
    const drawnHeight = imageHeight * scale;
    offsetY = (containerHeight - drawnHeight) / 2;
  } else {
    scale = containerHeight / imageHeight;
    const drawnWidth = imageWidth * scale;
    offsetX = (containerWidth - drawnWidth) / 2;
  }

  return (
    <View style={styles.overlay} pointerEvents="none" collapsable={false}>
      {tracks.map(track => (
        <AnimatedTrackBox
          key={track.id}
          classId={track.classId}
          className={track.className}
          score={track.score}
          bbox={track.bbox}
          interpolationMs={track.interpolationMs}
          scale={scale}
          offsetX={offsetX}
          offsetY={offsetY}
          containerWidth={containerWidth}
          containerHeight={containerHeight}
        />
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  overlay: {
    ...StyleSheet.absoluteFillObject,
  },
  box: {
    position: 'absolute',
    borderWidth: 2,
    borderRadius: 4,
  },
  labelContainer: {
    position: 'absolute',
    borderRadius: 4,
    paddingHorizontal: 6,
    paddingVertical: 2,
    maxWidth: '90%',
  },
  labelText: {
    color: '#ffffff',
    fontSize: 11,
    fontWeight: '700',
  },
});
