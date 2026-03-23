import React from 'react';
import {
  ActivityIndicator,
  Image,
  ScrollView,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import Icon from 'react-native-vector-icons/MaterialIcons';
import { UI_TEXT } from '../constants/appText';
import { Colors, styles } from '../styles/appStyles';

type SourceType = 'camera' | 'gallery' | null;

type PreviewStripImage = {
  id: string;
  uri: string;
  sourceType: SourceType;
};

type AnnotatedPreviewCardProps = {
  images: PreviewStripImage[];
  selectedIndex: number;
  isAnnotatingPreview: boolean;
  onSelectImage: (index: number) => void;
  onFullscreen: (index: number) => void;
};

function getSourceLabel(sourceType: SourceType) {
  if (sourceType === 'camera') {
    return UI_TEXT.sourceCamera;
  }
  if (sourceType === 'gallery') {
    return UI_TEXT.sourceGallery;
  }
  return '';
}

export function AnnotatedPreviewCard({
  images,
  selectedIndex,
  isAnnotatingPreview,
  onSelectImage,
  onFullscreen,
}: AnnotatedPreviewCardProps) {
  return (
    <View style={styles.card}>
      <View style={styles.previewHeader}>
        <Text style={styles.sectionTitle}>{UI_TEXT.previewTitle}</Text>
      </View>

      {images.length > 0 ? (
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.previewStrip}
        >
          {images.map((image, index) => {
            const isSelected = index === selectedIndex;
            return (
              <TouchableOpacity
                key={image.id}
                style={[
                  styles.previewStripChip,
                  isSelected
                    ? styles.previewStripChipSelected
                    : styles.previewStripChipDefault,
                ]}
                activeOpacity={0.9}
                onPress={() => onSelectImage(index)}
              >
                <Image
                  source={{ uri: image.uri }}
                  style={styles.previewStripChipImage}
                  resizeMode="cover"
                />
                <TouchableOpacity
                  style={styles.previewFullscreenOverlay}
                  onPress={() => onFullscreen(index)}
                  activeOpacity={0.8}
                >
                  <Icon name="fullscreen" size={20} color={Colors.white} />
                </TouchableOpacity>
                <View style={styles.previewStripSourcePill}>
                  <Text style={styles.previewStripSourcePillText}>
                    {getSourceLabel(image.sourceType)}
                  </Text>
                </View>
              </TouchableOpacity>
            );
          })}

          {isAnnotatingPreview ? (
            <View style={[styles.previewStripChip, styles.previewStripAnnotatingChip]}>
              <ActivityIndicator size="small" color={Colors.primary} />
              <Text style={styles.previewStripAnnotatingText}>{UI_TEXT.previewAnnotating}</Text>
            </View>
          ) : null}
        </ScrollView>
      ) : (
        <View style={styles.placeholderContainer}>
          <Text style={styles.placeholderText}>{UI_TEXT.noImagePlaceholder}</Text>
        </View>
      )}
    </View>
  );
}
