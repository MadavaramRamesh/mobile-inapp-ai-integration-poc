import React from 'react';
import {
  ActivityIndicator,
  Animated,
  GestureResponderEvent,
  LayoutChangeEvent,
  Modal,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import { UI_TEXT } from '../constants/appText';
import { Colors, styles } from '../styles/appStyles';

type PreviewFullscreenModalProps = {
  visible: boolean;
  imageUri: string | null;
  isPreviewActionsVisible: boolean;
  isSavingPreviewImage: boolean;
  fullscreenScale: Animated.Value;
  fullscreenTranslateX: Animated.Value;
  fullscreenTranslateY: Animated.Value;
  onClose: () => void;
  onImageLayout: (event: LayoutChangeEvent) => void;
  onTouchStart: (event: GestureResponderEvent) => void;
  onTouchMove: (event: GestureResponderEvent) => void;
  onTouchEnd: () => void;
  onTouchCancel: () => void;
  onSavePreview: () => void;
  onHideActions: () => void;
};

export function PreviewFullscreenModal({
  visible,
  imageUri,
  isPreviewActionsVisible,
  isSavingPreviewImage,
  fullscreenScale,
  fullscreenTranslateX,
  fullscreenTranslateY,
  onClose,
  onImageLayout,
  onTouchStart,
  onTouchMove,
  onTouchEnd,
  onTouchCancel,
  onSavePreview,
  onHideActions,
}: PreviewFullscreenModalProps) {
  return (
    <Modal
      visible={visible}
      transparent
      animationType="fade"
      onRequestClose={onClose}
    >
      <View style={styles.previewFullscreenBackdrop}>
        <View style={styles.previewFullscreenTopBar}>
          <TouchableOpacity
            style={styles.previewFullscreenCloseButton}
            onPress={onClose}
            activeOpacity={0.85}
          >
            <Text style={styles.previewFullscreenCloseText}>
              {UI_TEXT.fullscreenCloseIcon}
            </Text>
          </TouchableOpacity>
        </View>

        {imageUri ? (
          <View
            style={styles.previewFullscreenImageWrap}
            onLayout={onImageLayout}
            onTouchStart={onTouchStart}
            onTouchMove={onTouchMove}
            onTouchEnd={onTouchEnd}
            onTouchCancel={onTouchCancel}
          >
            <Animated.Image
              source={{ uri: imageUri }}
              style={[
                styles.previewFullscreenImage,
                {
                  transform: [
                    { scale: fullscreenScale },
                    { translateX: fullscreenTranslateX },
                    { translateY: fullscreenTranslateY },
                  ],
                },
              ]}
              resizeMode="contain"
            />
          </View>
        ) : null}

        {isPreviewActionsVisible ? (
          <View style={styles.previewFullscreenActions}>
            <TouchableOpacity
              style={styles.previewDownloadButton}
              onPress={onSavePreview}
              disabled={isSavingPreviewImage}
              activeOpacity={0.85}
            >
              {isSavingPreviewImage ? (
                <ActivityIndicator size="small" color={Colors.white} />
              ) : (
                <Text style={styles.previewDownloadButtonText}>
                  {UI_TEXT.fullscreenDownloadButton}
                </Text>
              )}
            </TouchableOpacity>
            <TouchableOpacity
              style={styles.previewDismissActionButton}
              onPress={onHideActions}
              activeOpacity={0.85}
            >
              <Text style={styles.previewDismissActionText}>
                {UI_TEXT.fullscreenHideButton}
              </Text>
            </TouchableOpacity>
          </View>
        ) : (
          <View style={styles.previewFullscreenHintWrap}>
            <Text style={styles.previewFullscreenHintText}>
              {UI_TEXT.fullscreenHint}
            </Text>
          </View>
        )}
      </View>
    </Modal>
  );
}
