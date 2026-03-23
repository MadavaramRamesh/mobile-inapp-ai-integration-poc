import React from 'react';
import { Text, TouchableOpacity, View } from 'react-native';
import Icon from 'react-native-vector-icons/MaterialIcons';
import { UI_TEXT } from '../constants/appText';
import { Colors, styles } from '../styles/appStyles';

type ImageSourceCardProps = {
  disabled: boolean;
  onPressCamera: () => void;
  onPressGallery: () => void;
  onPressLiveScan: () => void;
};

export function ImageSourceCard({
  disabled,
  onPressCamera,
  onPressGallery,
  onPressLiveScan,
}: ImageSourceCardProps) {
  return (
    <View style={styles.card}>
      <Text style={styles.sectionTitle}>{UI_TEXT.chooseImageSourceTitle}</Text>
      <View style={styles.imageSourceIconRow}>
        <TouchableOpacity
          style={[styles.imageSourceIconBtn, styles.imageSourceIconBtnPrimary]}
          onPress={onPressCamera}
          disabled={disabled}
          activeOpacity={0.85}
        >
          <Icon name="photo-camera" size={20} color={Colors.systemBlue} />
          <Text style={[styles.imageSourceIconBtnText, styles.imageSourceIconBtnTextPrimary]}>
            Camera
          </Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={styles.imageSourceIconBtn}
          onPress={onPressGallery}
          disabled={disabled}
          activeOpacity={0.85}
        >
          <Icon name="photo-library" size={20} color={Colors.systemBlue} />
          <Text style={styles.imageSourceIconBtnText}>Gallery</Text>
        </TouchableOpacity>
        <TouchableOpacity
          style={styles.imageSourceIconBtn}
          onPress={onPressLiveScan}
          disabled={disabled}
          activeOpacity={0.85}
        >
          <Icon name="videocam" size={20} color={Colors.systemBlue} />
          <Text style={styles.imageSourceIconBtnText}>Live Scan</Text>
        </TouchableOpacity>
      </View>
    </View>
  );
}
