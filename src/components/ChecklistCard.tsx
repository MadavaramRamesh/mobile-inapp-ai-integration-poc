import React, { useEffect, useRef, useState } from 'react';
import { Text, TouchableOpacity, View } from 'react-native';
import Icon from 'react-native-vector-icons/MaterialIcons';
import { UI_TEXT } from '../constants/appText';
import { type ChecklistItem } from '../constants/modelConfig';
import { Colors, styles } from '../styles/appStyles';

type ChecklistCardProps = {
  items: ChecklistItem[];
  detectedClasses: Set<string>;
  disabled: boolean;
  onPressCamera: (classKey: string) => void;
  onPressGallery: (classKey: string) => void;
};

export function ChecklistCard({
  items,
  detectedClasses,
  disabled,
  onPressCamera,
  onPressGallery,
}: ChecklistCardProps) {
  const [expanded, setExpanded] = useState(false);
  const prevDetectedCount = useRef(0);

  const detectedCount = items.filter(item => detectedClasses.has(item.key)).length;

  useEffect(() => {
    if (prevDetectedCount.current === 0 && detectedCount > 0) {
      setExpanded(true);
    }
    prevDetectedCount.current = detectedCount;
  }, [detectedCount]);

  const toggleExpanded = () => setExpanded(prev => !prev);

  const allDetected = detectedCount === items.length;

  return (
    <View style={styles.card}>
      <View style={styles.checklistHeaderRow}>
        <Text style={styles.sectionTitle}>{UI_TEXT.checklistTitle}</Text>
        <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
          <View
            style={[
              styles.checklistCountPill,
              allDetected ? styles.checklistCountPillGreen : styles.checklistCountPillGray,
            ]}
          >
            <Text
              style={[
                styles.checklistCountPillText,
                allDetected ? null : styles.checklistCountPillTextGray,
              ]}
            >
              {detectedCount} / {items.length}
            </Text>
          </View>
          <TouchableOpacity
            style={styles.checklistToggleBtn}
            onPress={toggleExpanded}
            activeOpacity={0.8}
          >
            <Text style={styles.checklistToggleIcon}>{expanded ? '▴' : '▾'}</Text>
          </TouchableOpacity>
        </View>
      </View>

      {expanded && (
        <View style={{ marginTop: 10 }}>
          {items.map((item, index) => {
            const isDetected = detectedClasses.has(item.key);
            const isLast = index === items.length - 1;
            return (
              <View
                key={item.key}
                style={[
                  styles.checklistRow,
                  isLast ? { borderBottomWidth: 0 } : null,
                ]}
              >
                <Text style={styles.checklistLabel}>{item.label}</Text>
                {isDetected ? (
                  <View style={styles.checklistDetectedBadgeWrap}>
                    <View style={styles.checklistDetectedBadge}>
                      <Icon name="check" size={18} color={Colors.white} />
                    </View>
                  </View>
                ) : (
                  <View style={styles.checklistItemButtons}>
                    <TouchableOpacity
                      onPress={() => onPressCamera(item.key)}
                      disabled={disabled}
                      activeOpacity={0.7}
                      style={styles.checklistUploadBtn}
                    >
                      <Icon name="photo-camera" size={18} color={Colors.systemBlue} />
                    </TouchableOpacity>
                    <TouchableOpacity
                      onPress={() => onPressGallery(item.key)}
                      disabled={disabled}
                      activeOpacity={0.7}
                      style={styles.checklistUploadBtn}
                    >
                      <Icon name="photo-library" size={18} color={Colors.systemBlue} />
                    </TouchableOpacity>
                  </View>
                )}
              </View>
            );
          })}
        </View>
      )}
    </View>
  );
}
