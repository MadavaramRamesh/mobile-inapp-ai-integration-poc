import RNFS from 'react-native-fs';
import { Buffer } from 'buffer';
import { NativeModules } from 'react-native';
import { type Detection } from '../types/yolox';

const PREVIEW_SCAN_STEP = 3;
const PREVIEW_CONTENT_BRIGHTNESS = 20;
const PREVIEW_BAND_MARGIN = 6;
const ANNOTATION_STROKE_WIDTH = 4;
const ANNOTATION_COLORS: Array<[number, number, number]> = [
  [121, 185, 40],
  [30, 108, 210],
  [220, 106, 12],
  [239, 68, 68],
  [0, 122, 255],
  [168, 85, 247],
  [14, 165, 233],
  [251, 113, 133],
];
const LABEL_TEXT_COLOR: [number, number, number] = [255, 255, 255];
const LABEL_GLYPH_SCALE = 2;
const LABEL_GLYPH_WIDTH = 5;
const LABEL_GLYPH_HEIGHT = 7;
const LABEL_CHAR_SPACING = 1;
const LABEL_PADDING_X = 4;
const LABEL_PADDING_Y = 3;
const MAX_LABEL_CHARS = 26;

type SkiaModule = typeof import('@shopify/react-native-skia');

let cachedSkiaModule: SkiaModule | null | undefined;

type NativeYoloxImageProcessorModule = {
  annotateImage?: (processingPath: string, detections: Detection[]) => Promise<string | null>;
};

const nativeYoloxImageProcessor = NativeModules
  .YoloxImageProcessor as NativeYoloxImageProcessorModule | undefined;

function getSkiaModule(): SkiaModule | null {
  if (cachedSkiaModule !== undefined) {
    return cachedSkiaModule;
  }
  try {
    cachedSkiaModule = require('@shopify/react-native-skia') as SkiaModule;
  } catch (error) {
    console.warn('[Image] Skia module unavailable, using jpeg-js fallback:', error);
    cachedSkiaModule = null;
  }
  return cachedSkiaModule;
}

const FONT_5X7: Record<string, string[]> = {
  A: ['01110', '10001', '10001', '11111', '10001', '10001', '10001'],
  B: ['11110', '10001', '10001', '11110', '10001', '10001', '11110'],
  C: ['01111', '10000', '10000', '10000', '10000', '10000', '01111'],
  D: ['11110', '10001', '10001', '10001', '10001', '10001', '11110'],
  E: ['11111', '10000', '10000', '11110', '10000', '10000', '11111'],
  F: ['11111', '10000', '10000', '11110', '10000', '10000', '10000'],
  G: ['01111', '10000', '10000', '10111', '10001', '10001', '01110'],
  H: ['10001', '10001', '10001', '11111', '10001', '10001', '10001'],
  I: ['11111', '00100', '00100', '00100', '00100', '00100', '11111'],
  J: ['00001', '00001', '00001', '00001', '10001', '10001', '01110'],
  K: ['10001', '10010', '10100', '11000', '10100', '10010', '10001'],
  L: ['10000', '10000', '10000', '10000', '10000', '10000', '11111'],
  M: ['10001', '11011', '10101', '10101', '10001', '10001', '10001'],
  N: ['10001', '11001', '10101', '10011', '10001', '10001', '10001'],
  O: ['01110', '10001', '10001', '10001', '10001', '10001', '01110'],
  P: ['11110', '10001', '10001', '11110', '10000', '10000', '10000'],
  Q: ['01110', '10001', '10001', '10001', '10101', '10010', '01101'],
  R: ['11110', '10001', '10001', '11110', '10100', '10010', '10001'],
  S: ['01111', '10000', '10000', '01110', '00001', '00001', '11110'],
  T: ['11111', '00100', '00100', '00100', '00100', '00100', '00100'],
  U: ['10001', '10001', '10001', '10001', '10001', '10001', '01110'],
  V: ['10001', '10001', '10001', '10001', '10001', '01010', '00100'],
  W: ['10001', '10001', '10001', '10101', '10101', '10101', '01010'],
  X: ['10001', '10001', '01010', '00100', '01010', '10001', '10001'],
  Y: ['10001', '10001', '01010', '00100', '00100', '00100', '00100'],
  Z: ['11111', '00001', '00010', '00100', '01000', '10000', '11111'],
  0: ['01110', '10001', '10011', '10101', '11001', '10001', '01110'],
  1: ['00100', '01100', '00100', '00100', '00100', '00100', '01110'],
  2: ['01110', '10001', '00001', '00010', '00100', '01000', '11111'],
  3: ['11110', '00001', '00001', '01110', '00001', '00001', '11110'],
  4: ['00010', '00110', '01010', '10010', '11111', '00010', '00010'],
  5: ['11111', '10000', '10000', '11110', '00001', '00001', '11110'],
  6: ['01110', '10000', '10000', '11110', '10001', '10001', '01110'],
  7: ['11111', '00001', '00010', '00100', '01000', '01000', '01000'],
  8: ['01110', '10001', '10001', '01110', '10001', '10001', '01110'],
  9: ['01110', '10001', '10001', '01111', '00001', '00001', '01110'],
  _: ['00000', '00000', '00000', '00000', '00000', '00000', '11111'],
  '-': ['00000', '00000', '00000', '11111', '00000', '00000', '00000'],
  ' ': ['00000', '00000', '00000', '00000', '00000', '00000', '00000'],
};

export type PreviewCrop = {
  left: number;
  top: number;
  width: number;
  height: number;
};

export type PreviewBuildResult = {
  uri: string;
  crop: PreviewCrop | null;
  previewSource: string;
  fileBase64Length: number;
  cropTop: number;
  cropBottom: number;
  cropLeft: number;
  cropRight: number;
};

function findDominantBand(values: number[], threshold: number) {
  if (values.length === 0) {
    return { start: 0, end: 0, length: 1 };
  }

  let bestStart = 0;
  let bestEnd = values.length - 1;
  let bestLen = 0;
  let runStart = -1;

  for (let i = 0; i < values.length; i += 1) {
    if (values[i] >= threshold) {
      if (runStart < 0) {
        runStart = i;
      }
      continue;
    }

    if (runStart >= 0) {
      const runLen = i - runStart;
      if (runLen > bestLen) {
        bestLen = runLen;
        bestStart = runStart;
        bestEnd = i - 1;
      }
      runStart = -1;
    }
  }

  if (runStart >= 0) {
    const runLen = values.length - runStart;
    if (runLen > bestLen) {
      bestLen = runLen;
      bestStart = runStart;
      bestEnd = values.length - 1;
    }
  }

  if (bestLen === 0) {
    return { start: 0, end: values.length - 1, length: values.length };
  }

  return { start: bestStart, end: bestEnd, length: bestLen };
}

export async function buildPreviewFromFile(
  processingPath: string,
  fallbackDisplayUri: string
): Promise<PreviewBuildResult> {
  try {
    const JPEG = require('jpeg-js');
    const sourceBase64 = await RNFS.readFile(processingPath, 'base64');
    const sourceBytes = new Uint8Array(Buffer.from(sourceBase64, 'base64'));
    const decoded = JPEG.decode(sourceBytes, { useTArray: true });

    if (!decoded?.data || !decoded.width || !decoded.height) {
      return {
        uri: fallbackDisplayUri,
        crop: null,
        previewSource: 'display_uri',
        fileBase64Length: sourceBase64.length,
        cropTop: 0,
        cropBottom: 0,
        cropLeft: 0,
        cropRight: 0,
      };
    }

    const width = decoded.width;
    const height = decoded.height;
    const rgba = decoded.data as Uint8Array;

    const rowMeans: number[] = [];
    for (let y = 0; y < height; y += PREVIEW_SCAN_STEP) {
      let sum = 0;
      let count = 0;
      for (let x = 0; x < width; x += PREVIEW_SCAN_STEP) {
        const idx = (y * width + x) * 4;
        sum += (rgba[idx] + rgba[idx + 1] + rgba[idx + 2]) / 3;
        count += 1;
      }
      rowMeans.push(count > 0 ? sum / count : 0);
    }

    const rowBand = findDominantBand(rowMeans, PREVIEW_CONTENT_BRIGHTNESS);

    const rowStart = Math.max(0, rowBand.start - PREVIEW_BAND_MARGIN);
    const rowEnd = Math.min(rowMeans.length - 1, rowBand.end + PREVIEW_BAND_MARGIN);

    const top = rowStart * PREVIEW_SCAN_STEP;
    const bottomExclusive = Math.min(height, (rowEnd + 1) * PREVIEW_SCAN_STEP);

    const cropTop = Math.max(0, top);
    const cropBottom = Math.max(0, height - bottomExclusive);
    const cropLeft = 0;
    const cropRight = 0;

    const candidateCropHeight = Math.max(1, height - cropTop - cropBottom);
    const candidateCropWidth = Math.max(1, width - cropLeft - cropRight);
    const shouldCrop =
      cropTop + cropBottom >= 80 &&
      candidateCropHeight >= Math.floor(height * 0.22) &&
      candidateCropWidth >= Math.floor(width * 0.22);
    console.log(
      '[Image] Preview crop candidate:',
      `source=${width}x${height}`,
      `rowBand=${rowBand.start}-${rowBand.end}`,
      `bars(top,bottom,left,right)=(${cropTop},${cropBottom},${cropLeft},${cropRight})`,
      `crop=${candidateCropWidth}x${candidateCropHeight}`,
      `apply=${shouldCrop}`
    );

    if (!shouldCrop) {
      return {
        uri: fallbackDisplayUri,
        crop: null,
        previewSource: 'display_uri',
        fileBase64Length: sourceBase64.length,
        cropTop,
        cropBottom,
        cropLeft,
        cropRight,
      };
    }

    const x1 = Math.min(width - 2, cropLeft);
    const y1 = Math.min(height - 2, cropTop);
    const x2 = Math.max(x1 + 1, width - cropRight);
    const y2 = Math.max(y1 + 1, height - cropBottom);
    const cropWidth = Math.max(1, x2 - x1);
    const cropHeight = Math.max(1, y2 - y1);

    const croppedData = new Uint8Array(cropWidth * cropHeight * 4);
    for (let y = 0; y < cropHeight; y += 1) {
      const srcStart = ((y1 + y) * width + x1) * 4;
      const srcEnd = srcStart + cropWidth * 4;
      const dstStart = y * cropWidth * 4;
      croppedData.set(rgba.subarray(srcStart, srcEnd), dstStart);
    }

    const encoded = JPEG.encode(
      { data: croppedData, width: cropWidth, height: cropHeight },
      92
    );
    const outputPath = `${RNFS.CachesDirectoryPath}/preview_crop_${Date.now()}.jpg`;
    const outputBase64 = Buffer.from(encoded.data).toString('base64');
    await RNFS.writeFile(outputPath, outputBase64, 'base64');

    return {
      uri: `file://${outputPath}`,
      crop: { left: x1, top: y1, width: cropWidth, height: cropHeight },
      previewSource: 'cropped_display_uri',
      fileBase64Length: sourceBase64.length,
      cropTop,
      cropBottom,
      cropLeft,
      cropRight,
    };
  } catch (error) {
    console.warn('[Image] Preview crop failed:', error);
    return {
      uri: fallbackDisplayUri,
      crop: null,
      previewSource: 'display_uri',
      fileBase64Length: 0,
      cropTop: 0,
      cropBottom: 0,
      cropLeft: 0,
      cropRight: 0,
    };
  }
}

function clampInt(value: number, min: number, max: number) {
  return Math.max(min, Math.min(max, Math.round(value)));
}

function setPixel(
  rgba: Uint8Array,
  width: number,
  x: number,
  y: number,
  color: [number, number, number]
) {
  const idx = (y * width + x) * 4;
  rgba[idx] = color[0];
  rgba[idx + 1] = color[1];
  rgba[idx + 2] = color[2];
  rgba[idx + 3] = 255;
}

function drawFilledRect(
  rgba: Uint8Array,
  width: number,
  height: number,
  left: number,
  top: number,
  rectWidth: number,
  rectHeight: number,
  color: [number, number, number]
) {
  const x1 = clampInt(left, 0, width - 1);
  const y1 = clampInt(top, 0, height - 1);
  const x2 = clampInt(left + rectWidth - 1, 0, width - 1);
  const y2 = clampInt(top + rectHeight - 1, 0, height - 1);

  for (let y = y1; y <= y2; y += 1) {
    for (let x = x1; x <= x2; x += 1) {
      setPixel(rgba, width, x, y, color);
    }
  }
}

function glyphAdvance() {
  return (LABEL_GLYPH_WIDTH + LABEL_CHAR_SPACING) * LABEL_GLYPH_SCALE;
}

function measureGlyphTextWidth(text: string) {
  if (!text) {
    return 0;
  }
  const advance = glyphAdvance();
  return text.length * advance - LABEL_CHAR_SPACING * LABEL_GLYPH_SCALE;
}

function sanitizeLabelText(text: string) {
  return text
    .toUpperCase()
    .replace(/[^A-Z0-9_ -]/g, ' ')
    .slice(0, MAX_LABEL_CHARS);
}

function drawGlyphText(
  rgba: Uint8Array,
  width: number,
  height: number,
  text: string,
  left: number,
  top: number,
  color: [number, number, number]
) {
  let cursorX = left;
  const scale = LABEL_GLYPH_SCALE;
  const advance = glyphAdvance();

  for (const rawChar of text) {
    const glyph = FONT_5X7[rawChar] || FONT_5X7[' '];
    for (let row = 0; row < LABEL_GLYPH_HEIGHT; row += 1) {
      const rowBits = glyph[row] || '00000';
      for (let col = 0; col < LABEL_GLYPH_WIDTH; col += 1) {
        if (rowBits[col] !== '1') {
          continue;
        }
        const px = cursorX + col * scale;
        const py = top + row * scale;
        for (let sy = 0; sy < scale; sy += 1) {
          for (let sx = 0; sx < scale; sx += 1) {
            const x = px + sx;
            const y = py + sy;
            if (x >= 0 && x < width && y >= 0 && y < height) {
              setPixel(rgba, width, x, y, color);
            }
          }
        }
      }
    }
    cursorX += advance;
  }
}

function drawLabelForBox(
  rgba: Uint8Array,
  width: number,
  height: number,
  bbox: [number, number, number, number],
  label: string,
  bgColor: [number, number, number]
) {
  let text = sanitizeLabelText(label);
  if (!text) {
    return;
  }

  const maxTextWidth = Math.max(8, width - LABEL_PADDING_X * 2 - 4);
  while (text.length > 0 && measureGlyphTextWidth(text) > maxTextWidth) {
    text = text.slice(0, -1);
  }
  if (!text) {
    return;
  }

  const textWidth = measureGlyphTextWidth(text);
  const textHeight = LABEL_GLYPH_HEIGHT * LABEL_GLYPH_SCALE;
  const boxWidth = textWidth + LABEL_PADDING_X * 2;
  const boxHeight = textHeight + LABEL_PADDING_Y * 2;

  const x1 = clampInt(bbox[0], 0, width - 1);
  const y1 = clampInt(bbox[1], 0, height - 1);

  let labelX = x1;
  if (labelX + boxWidth > width) {
    labelX = Math.max(0, width - boxWidth);
  }

  let labelY = y1 - boxHeight - 2;
  if (labelY < 0) {
    labelY = y1 + 2;
  }
  if (labelY + boxHeight > height) {
    labelY = Math.max(0, height - boxHeight);
  }

  drawFilledRect(rgba, width, height, labelX, labelY, boxWidth, boxHeight, bgColor);
  drawGlyphText(
    rgba,
    width,
    height,
    text,
    labelX + LABEL_PADDING_X,
    labelY + LABEL_PADDING_Y,
    LABEL_TEXT_COLOR
  );
}

function drawBoxOnImage(
  rgba: Uint8Array,
  width: number,
  height: number,
  bbox: [number, number, number, number],
  color: [number, number, number]
) {
  const x1 = clampInt(bbox[0], 0, width - 1);
  const y1 = clampInt(bbox[1], 0, height - 1);
  const x2 = clampInt(bbox[2], 0, width - 1);
  const y2 = clampInt(bbox[3], 0, height - 1);

  if (x2 <= x1 || y2 <= y1) {
    return;
  }

  for (let t = 0; t < ANNOTATION_STROKE_WIDTH; t += 1) {
    const topY = clampInt(y1 + t, 0, height - 1);
    const bottomY = clampInt(y2 - t, 0, height - 1);
    const leftX = clampInt(x1 + t, 0, width - 1);
    const rightX = clampInt(x2 - t, 0, width - 1);

    for (let x = x1; x <= x2; x += 1) {
      setPixel(rgba, width, x, topY, color);
      setPixel(rgba, width, x, bottomY, color);
    }

    for (let y = y1; y <= y2; y += 1) {
      setPixel(rgba, width, leftX, y, color);
      setPixel(rgba, width, rightX, y, color);
    }
  }
}

export async function buildAnnotatedImageFromDetections(
  processingPath: string,
  detections: Detection[]
) {
  if (detections.length === 0) {
    return null;
  }

  const nativeResult = await buildAnnotatedImageFromDetectionsNative(
    processingPath,
    detections
  );
  if (nativeResult) {
    return nativeResult;
  }

  const skiaResult = await buildAnnotatedImageFromDetectionsWithSkia(
    processingPath,
    detections
  );
  if (skiaResult) {
    return skiaResult;
  }

  return buildAnnotatedImageFromDetectionsWithJpegJs(processingPath, detections);
}

async function buildAnnotatedImageFromDetectionsNative(
  processingPath: string,
  detections: Detection[]
) {
  if (typeof nativeYoloxImageProcessor?.annotateImage !== 'function') {
    return null;
  }

  try {
    return await nativeYoloxImageProcessor.annotateImage(processingPath, detections);
  } catch (error) {
    console.warn('[Image] Native annotation failed, using JS fallback:', error);
    return null;
  }
}

async function buildAnnotatedImageFromDetectionsWithSkia(
  processingPath: string,
  detections: Detection[]
) {
  const skiaModule = getSkiaModule();
  if (!skiaModule) {
    return null;
  }

  const {
    ImageFormat,
    PaintStyle,
    Skia,
  } = skiaModule;

  try {
    console.log('[Annotate/Skia] Starting Skia annotation...');
    const t0 = Date.now();
    const sourceBase64 = await RNFS.readFile(processingPath, 'base64');
    console.log(`[Annotate/Skia] File read: ${Date.now() - t0}ms`);

    const t1 = Date.now();
    const encodedData = Skia.Data.fromBase64(sourceBase64);
    const image = Skia.Image.MakeImageFromEncoded(encodedData);
    console.log(`[Annotate/Skia] Skia decode: ${Date.now() - t1}ms`);
    if (!image) {
      throw new Error('Skia failed to decode source image.');
    }

    const width = image.width();
    const height = image.height();
    if (width <= 0 || height <= 0) {
      throw new Error(`Invalid decoded size: ${width}x${height}`);
    }

    const t2 = Date.now();
    const surface = Skia.Surface.Make(width, height);
    if (!surface) {
      throw new Error('Skia failed to create drawing surface.');
    }

    const canvas = surface.getCanvas();
    const imagePaint = Skia.Paint();
    canvas.drawImage(image, 0, 0, imagePaint);

    const strokePaint = Skia.Paint();
    strokePaint.setStyle(PaintStyle.Stroke);
    strokePaint.setStrokeWidth(ANNOTATION_STROKE_WIDTH);
    strokePaint.setAntiAlias(true);

    const labelBgPaint = Skia.Paint();
    labelBgPaint.setStyle(PaintStyle.Fill);
    labelBgPaint.setAntiAlias(true);

    const labelTextPaint = Skia.Paint();
    labelTextPaint.setStyle(PaintStyle.Fill);
    labelTextPaint.setAntiAlias(true);
    labelTextPaint.setColor(Skia.Color('rgb(255, 255, 255)'));

    const fontSize = LABEL_GLYPH_HEIGHT * LABEL_GLYPH_SCALE + 4;
    let labelFont: ReturnType<typeof Skia.Font> | null = null;
    let fontMetrics: { ascent: number; descent: number } | null = null;
    let textHeight = fontSize + 4;
    try {
      // Try to get the system default typeface
      const fontMgr = Skia.FontMgr.System();
      const familyCount = fontMgr.countFamilies();
      let typeface = null;
      if (familyCount > 0) {
        const familyName = fontMgr.getFamilyName(0);
        const fontStyle = { weight: 400, width: 5, slant: 0 };
        typeface = fontMgr.matchFamilyStyle(familyName, fontStyle);
      }
      if (typeface) {
        labelFont = Skia.Font(typeface, fontSize);
      } else {
        // Try with null typeface as fallback
        labelFont = Skia.Font(null as any, fontSize);
      }
      fontMetrics = labelFont.getMetrics();
      textHeight = Math.ceil(fontMetrics.descent - fontMetrics.ascent);
    } catch (fontError) {
      console.warn('[Annotate/Skia] Font creation failed, drawing boxes only:', fontError);
      labelFont = null;
    }

    for (const det of detections) {
      const colorTuple = ANNOTATION_COLORS[Math.abs(det.classId) % ANNOTATION_COLORS.length];
      const color = Skia.Color(`rgb(${colorTuple[0]}, ${colorTuple[1]}, ${colorTuple[2]})`);

      const x1 = clampInt(det.bbox[0], 0, width - 1);
      const y1 = clampInt(det.bbox[1], 0, height - 1);
      const x2 = clampInt(det.bbox[2], 0, width - 1);
      const y2 = clampInt(det.bbox[3], 0, height - 1);

      if (x2 <= x1 || y2 <= y1) {
        continue;
      }

      strokePaint.setColor(color);
      canvas.drawRect(Skia.XYWHRect(x1, y1, x2 - x1, y2 - y1), strokePaint);

      // Skip label drawing if font creation failed
      if (!labelFont || !fontMetrics) {
        continue;
      }

      let text = sanitizeLabelText(det.className);
      if (!text) {
        continue;
      }
      const maxTextWidth = Math.max(8, width - LABEL_PADDING_X * 2 - 4);
      while (
        text.length > 0 &&
        labelFont.getTextWidth(text) > maxTextWidth
      ) {
        text = text.slice(0, -1);
      }
      if (!text) {
        continue;
      }

      const textWidth = labelFont.getTextWidth(text);
      const boxWidth = Math.ceil(textWidth + LABEL_PADDING_X * 2);
      const boxHeight = Math.ceil(textHeight + LABEL_PADDING_Y * 2);

      let labelX = x1;
      if (labelX + boxWidth > width) {
        labelX = Math.max(0, width - boxWidth);
      }

      let labelY = y1 - boxHeight - 2;
      if (labelY < 0) {
        labelY = y1 + 2;
      }
      if (labelY + boxHeight > height) {
        labelY = Math.max(0, height - boxHeight);
      }

      labelBgPaint.setColor(color);
      canvas.drawRect(Skia.XYWHRect(labelX, labelY, boxWidth, boxHeight), labelBgPaint);
      const baselineY = labelY + LABEL_PADDING_Y - fontMetrics.ascent;
      canvas.drawText(
        text,
        labelX + LABEL_PADDING_X,
        baselineY,
        labelTextPaint,
        labelFont
      );
    }
    console.log(`[Annotate/Skia] Canvas draw (${detections.length} boxes): ${Date.now() - t2}ms`);

    const t3 = Date.now();
    surface.flush();
    const encodedBase64 = surface
      .makeImageSnapshot()
      .encodeToBase64(ImageFormat.JPEG, 90);
    console.log(`[Annotate/Skia] Encode JPEG: ${Date.now() - t3}ms`);

    const t4 = Date.now();
    const outputPath = `${RNFS.CachesDirectoryPath}/annotated_${Date.now()}.jpg`;
    await RNFS.writeFile(outputPath, encodedBase64, 'base64');
    console.log(`[Annotate/Skia] File write: ${Date.now() - t4}ms`);
    console.log(`[Annotate/Skia] Total: ${Date.now() - t0}ms`);

    return `file://${outputPath}`;
  } catch (error) {
    console.warn('[Image] Skia annotation failed, using jpeg-js fallback:', error);
    return null;
  }
}

async function buildAnnotatedImageFromDetectionsWithJpegJs(
  processingPath: string,
  detections: Detection[]
) {
  try {
    const JPEG = require('jpeg-js');
    const sourceBase64 = await RNFS.readFile(processingPath, 'base64');
    const sourceBytes = new Uint8Array(Buffer.from(sourceBase64, 'base64'));
    const decoded = JPEG.decode(sourceBytes, { useTArray: true });

    if (!decoded?.data || !decoded.width || !decoded.height) {
      return null;
    }

    const width = decoded.width;
    const height = decoded.height;
    const rgba = decoded.data as Uint8Array;

    for (const det of detections) {
      const color = ANNOTATION_COLORS[Math.abs(det.classId) % ANNOTATION_COLORS.length];
      drawBoxOnImage(rgba, width, height, det.bbox, color);
      drawLabelForBox(rgba, width, height, det.bbox, det.className, color);
    }

    const encoded = JPEG.encode({ data: rgba, width, height }, 90);
    const outputPath = `${RNFS.CachesDirectoryPath}/annotated_${Date.now()}.jpg`;
    const outputBase64 = Buffer.from(encoded.data).toString('base64');
    await RNFS.writeFile(outputPath, outputBase64, 'base64');

    return `file://${outputPath}`;
  } catch (error) {
    console.warn('[Image] Annotated image generation failed:', error);
    return null;
  }
}
