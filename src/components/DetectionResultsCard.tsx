import React from 'react';
import { Text, TouchableOpacity, View } from 'react-native';
import { UI_TEXT } from '../constants/appText';
import { getClassLabel } from '../constants/modelConfig';
import { styles } from '../styles/appStyles';
import { formatMs } from '../utils/appImageUtils';

// Feature flag: keep false for now to hide below-threshold detections in UI.
const SHOW_BELOW_THRESHOLD_ITEMS = true;

type DetectionRow = {
  className: string;
  score: number;
  passed: boolean;
};

type DetectionTimings = {
  preprocessMs: number | null;
  inferenceMs: number | null;
  postprocessMs: number | null;
  annotateMs: number | null;
  overheadMs: number | null;
  totalMs: number | null;
};

type DetectionResultsCardProps = {
  detectionRows: DetectionRow[];
  detectionTimings: DetectionTimings;
  isMetaExpanded: boolean;
  onToggleMeta: () => void;
};

export function DetectionResultsCard({
  detectionRows,
  detectionTimings,
  isMetaExpanded,
  onToggleMeta,
}: DetectionResultsCardProps) {
  const visibleDetectionRows = SHOW_BELOW_THRESHOLD_ITEMS
    ? detectionRows
    : detectionRows.filter(item => item.passed);

  return (
    <View style={styles.card}>
      <View style={styles.resultsHeaderRow}>
        <Text style={styles.sectionTitle}>{UI_TEXT.detectionResultsTitle}</Text>
        <TouchableOpacity
          style={styles.resultsToggleButton}
          onPress={onToggleMeta}
          activeOpacity={0.8}
        >
          <Text style={styles.resultsToggleIcon}>{'i'}</Text>
        </TouchableOpacity>
      </View>

      {isMetaExpanded ? (
        <View style={styles.resultsMetaDropdown}>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.foundObjectsLabelPrefix} ${visibleDetectionRows.length} ${UI_TEXT.foundObjectsLabelSuffix}`}
          </Text>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.preprocessingTimeLabel}: ${formatMs(detectionTimings.preprocessMs)}`}
          </Text>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.inferenceTimeLabel}: ${formatMs(detectionTimings.inferenceMs)}`}
          </Text>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.postprocessTimeLabel}: ${formatMs(detectionTimings.postprocessMs)}`}
          </Text>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.annotatingTimeLabel}: ${formatMs(detectionTimings.annotateMs)}`}
          </Text>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.overheadTimeLabel}: ${formatMs(detectionTimings.overheadMs)}`}
          </Text>
          <Text style={styles.resultSubMetaText}>
            {`${UI_TEXT.totalTimeLabel}: ${formatMs(detectionTimings.totalMs)}`}
          </Text>
        </View>
      ) : null}

      {visibleDetectionRows.length === 0 ? (
        <View style={styles.noDetectionRow}>
          <Text style={styles.noDetectionText}>{UI_TEXT.noObjectsDetected}</Text>
        </View>
      ) : (
        <View style={styles.detectionList}>
          {visibleDetectionRows.map((item, index) => (
            <View
              key={`${item.className}-${index}-${item.score.toFixed(4)}`}
              style={item.passed ? styles.groupedItem : styles.detectionItem}
            >
              <View style={styles.resultRowLeft}>
                <Text style={item.passed ? styles.groupedClassName : styles.detClass}>
                  {getClassLabel(item.className)}
                </Text>
              </View>
              <Text style={item.passed ? styles.groupedMeta : styles.detConf}>
                {(item.score * 100).toFixed(1)}%
              </Text>
            </View>
          ))}
        </View>
      )}
    </View>
  );
}
