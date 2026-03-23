import React from 'react';
import { ActivityIndicator, Text, View } from 'react-native';
import { UI_TEXT } from '../constants/appText';
import { Colors, styles } from '../styles/appStyles';

type GlobalLoadingOverlayProps = {
  loading: boolean;
  processingStage: string;
};

export function GlobalLoadingOverlay({
  loading,
  processingStage,
}: GlobalLoadingOverlayProps) {
  if (!loading) {
    return null;
  }

  return (
    <View style={styles.loadingOverlay}>
      <ActivityIndicator size="large" color={Colors.primary} />
      <Text style={styles.loadingText}>
        {processingStage || UI_TEXT.loadingFallback}
      </Text>
    </View>
  );
}
