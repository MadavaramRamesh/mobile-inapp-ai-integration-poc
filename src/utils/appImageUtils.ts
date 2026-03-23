import { Asset } from 'react-native-image-picker';

function getDisplayUri(uri: string) {
  if (
    uri.startsWith('file://') ||
    uri.startsWith('content://') ||
    uri.startsWith('http://') ||
    uri.startsWith('https://')
  ) {
    return uri;
  }

  return `file://${uri}`;
}

function getProcessingUri(asset: Asset) {
  const raw = asset.uri || '';
  if (raw.startsWith('file://')) {
    return raw.replace('file://', '');
  }
  if (raw.startsWith('/')) {
    return raw;
  }
  if (raw.startsWith('content://') && asset.originalPath) {
    return asset.originalPath;
  }
  return raw;
}

export function resolveDisplayAndProcessingUri(asset: Asset) {
  const processingUri = getProcessingUri(asset);
  const preferredDisplayUri = getDisplayUri(asset.uri || processingUri);

  const processingPath =
    processingUri.startsWith('file://') ? processingUri.replace('file://', '') : processingUri;

  return {
    displayUri: preferredDisplayUri,
    processingUri: processingPath,
  };
}

export function summarizeUri(uri: string) {
  if (!uri) {
    return '(empty)';
  }
  const limit = 64;
  return uri.length <= limit ? uri : `${uri.slice(0, limit)}...`;
}

export function stripFileScheme(uri: string) {
  return uri.startsWith('file://') ? uri.replace('file://', '') : uri;
}

export function getPathExtension(path: string) {
  const fileName = path.split('/').pop() || '';
  const dotIndex = fileName.lastIndexOf('.');
  if (dotIndex < 0 || dotIndex === fileName.length - 1) {
    return 'jpg';
  }
  const ext = fileName.slice(dotIndex + 1).toLowerCase();
  return ext || 'jpg';
}

export function formatMs(value: number | null) {
  if (value === null || !Number.isFinite(value)) {
    return '-';
  }
  return `${Math.max(0, Math.round(value))} ms`;
}
