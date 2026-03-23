/**
 * @format
 */

import React from 'react';
import ReactTestRenderer from 'react-test-renderer';
import App from '../App';

jest.mock('onnxruntime-react-native', () => {
  class MockTensor {
    constructor(_type: string, _data: Float32Array, _dims: number[]) {}
  }

  return {
    InferenceSession: {
      create: jest.fn().mockResolvedValue({
        inputNames: ['images'],
        outputNames: ['output'],
        run: jest.fn().mockResolvedValue({
          output: {
            data: new Float32Array(0),
            dims: [1, 0, 18],
          },
        }),
      }),
    },
    Tensor: MockTensor,
  };
});

jest.mock('react-native-fs', () => ({
  DocumentDirectoryPath: '/mock-docs',
  MainBundlePath: '/mock-bundle',
  exists: jest.fn().mockResolvedValue(true),
  copyFile: jest.fn().mockResolvedValue(undefined),
  copyFileAssets: jest.fn().mockResolvedValue(undefined),
  readFile: jest.fn().mockResolvedValue(''),
}));

jest.mock('react-native-image-picker', () => ({
  launchCamera: jest.fn(),
  launchImageLibrary: jest.fn(),
}));

jest.mock('react-native-svg', () => {
  const ReactNative = jest.requireActual('react-native');
  return {
    __esModule: true,
    default: ({ children }: { children?: React.ReactNode }) => (
      <ReactNative.View>{children}</ReactNative.View>
    ),
    Rect: () => null,
    Text: ({ children }: { children?: React.ReactNode }) => (
      <ReactNative.Text>{children}</ReactNative.Text>
    ),
  };
});

test('renders correctly', async () => {
  await ReactTestRenderer.act(() => {
    ReactTestRenderer.create(<App />);
  });
});
