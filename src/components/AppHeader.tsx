import React, { useState } from 'react';
import { Image, Text, TouchableOpacity, View } from 'react-native';
import Icon from 'react-native-vector-icons/MaterialIcons';
import { styles } from '../styles/appStyles';
import { UI_TEXT } from '../constants/appText';

type AppHeaderProps = {
  onPressInfo: () => void;
};

export function AppHeader({
  onPressInfo
 }: AppHeaderProps) {
  return (
    <View style={styles.header}>
      <Image
        source={require('../assets/images/logo.png')}
        style={styles.headerLogo}
        resizeMode="contain"
      />
      <TouchableOpacity
        style={styles.infoButton}
        onPress={onPressInfo}
        activeOpacity={0.85}
      >
        <Text style={styles.infoButtonText}>{UI_TEXT.headerInfoIcon}</Text>
      </TouchableOpacity>
      
    </View>
  );
}
