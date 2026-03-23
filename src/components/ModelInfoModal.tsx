import React from 'react';
import { Modal, ScrollView, Text, TouchableOpacity, View } from 'react-native';
import { UI_TEXT } from '../constants/appText';
import {
  getClassLabel,
  getClassThreshold,
} from '../constants/modelConfig';
import { styles } from '../styles/appStyles';

type ModelInfoModalProps = {
  visible: boolean;
  modelLoaded: boolean;
  modelLabel: string;
  modelFileName: string;
  modelClassKeys: string[];
  modelShapeInfo: string | null;
  onClose: () => void;
};

export function ModelInfoModal({
  visible,
  modelLoaded,
  modelLabel,
  modelFileName,
  modelClassKeys,
  modelShapeInfo,
  onClose,
}: ModelInfoModalProps) {
  return (
    <Modal
      visible={visible}
      transparent
      animationType="fade"
      onRequestClose={onClose}
    >
      <View style={styles.modalBackdrop}>
        <View style={styles.modelInfoModalCard}>
          <View style={styles.modelInfoModalHeader}>
            <Text style={styles.modelInfoModalTitle}>{UI_TEXT.modelInfoTitle}</Text>
            <TouchableOpacity
              style={styles.modelInfoCloseButton}
              onPress={onClose}
              activeOpacity={0.8}
            >
              <Text style={styles.modelInfoCloseText}>{UI_TEXT.fullscreenCloseIcon}</Text>
            </TouchableOpacity>
          </View>
          <Text style={styles.modelInfoLine}>
            {modelLoaded
              ? `${UI_TEXT.modelInfoReadyPrefix} (${modelLabel} • ${modelFileName})`
              : UI_TEXT.modelInfoLoading}
          </Text>
          <Text style={styles.modelInfoLineMuted}>
            {modelShapeInfo || UI_TEXT.modelInfoShapeUnavailable}
          </Text>
          <Text style={styles.modelInfoSectionTitle}>
            {UI_TEXT.modelInfoThresholdSection}
          </Text>
          <ScrollView
            style={styles.modelInfoThresholdList}
            contentContainerStyle={styles.modelInfoThresholdContent}
            showsVerticalScrollIndicator={false}
          >
            {modelClassKeys.map((className, index) => (
              <View key={`${className}-${index}`} style={styles.modelInfoThresholdRow}>
                <Text style={styles.modelInfoThresholdClass}>
                  {getClassLabel(className)}
                </Text>
                <Text style={styles.modelInfoThresholdValue}>
                  {(getClassThreshold(className) * 100).toFixed(0)}%
                </Text>
              </View>
            ))}
          </ScrollView>
        </View>
      </View>
    </Modal>
  );
}
