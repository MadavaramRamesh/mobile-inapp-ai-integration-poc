const { getDefaultConfig, mergeConfig } = require('@react-native/metro-config');

/**
 * Metro configuration
 * https://reactnative.dev/docs/metro
 *
 * @type {import('@react-native/metro-config').MetroConfig}
 */
const config = {
    resolver: {
        assetExts: ['onnx', 'bin', 'txt', 'jpg', 'png', 'ttf', 'otf', 'db', 'mp4'],
    },
};

module.exports = mergeConfig(getDefaultConfig(__dirname), config);
