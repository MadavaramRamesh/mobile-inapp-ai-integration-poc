#!/usr/bin/env node
/**
 * Post-install patches for node_modules that need fixing for RN 0.84 / Gradle 9 compatibility.
 * Run automatically via "postinstall" script in package.json.
 */
const fs = require('fs');
const path = require('path');

const ROOT = path.resolve(__dirname, '..');

function patchFile(relPath, patches) {
    const absPath = path.join(ROOT, relPath);
    if (!fs.existsSync(absPath)) {
        console.warn(`[postinstall-patches] SKIP (not found): ${relPath}`);
        return;
    }
    let content = fs.readFileSync(absPath, 'utf-8');
    let changed = false;
    for (const [search, replace] of patches) {
        if (content.includes(search)) {
            content = content.replace(search, replace);
            changed = true;
        }
    }
    if (changed) {
        fs.writeFileSync(absPath, content, 'utf-8');
        console.log(`[postinstall-patches] PATCHED: ${relPath}`);
    } else {
        console.log(`[postinstall-patches] OK (already patched): ${relPath}`);
    }
}

// 1. react-native-worklets-core: Babel plugin uses deprecated @babel/plugin-proposal-* names
//    Renamed to @babel/plugin-transform-* in Babel 7.20+
patchFile('node_modules/react-native-worklets-core/src/plugin/index.js', [
    [
        '"@babel/plugin-proposal-optional-chaining"',
        '"@babel/plugin-transform-optional-chaining"',
    ],
    [
        '"@babel/plugin-proposal-nullish-coalescing-operator"',
        '"@babel/plugin-transform-nullish-coalescing-operator"',
    ],
]);

// 2. onnxruntime-react-native: VersionNumber class not available in Gradle 9
//    The check is only for RN < 0.71, not needed for RN 0.84
patchFile('node_modules/onnxruntime-react-native/android/build.gradle', [
    [
        '  if (VersionNumber.parse(REACT_NATIVE_VERSION) < VersionNumber.parse("0.71")) {\n    extractLibs "com.facebook.fbjni:fbjni:+:headers"\n    extractLibs "com.facebook.fbjni:fbjni:+"\n  }',
        '  // Patched: VersionNumber not available in Gradle 9, not needed for RN >= 0.71\n  // if (VersionNumber.parse(REACT_NATIVE_VERSION) < VersionNumber.parse("0.71")) {\n  //   extractLibs "com.facebook.fbjni:fbjni:+:headers"\n  //   extractLibs "com.facebook.fbjni:fbjni:+"\n  // }',
    ],
]);

// 3. @shopify/react-native-skia: ReanimatedProxy throws when reanimated is absent.
//    We don't use reanimated, but Skia's module initialization triggers the proxy getter.
//    Patch it to return a dummy proxy instead of throwing, so Skia can load fast GPU image paths.
//    Notice: Metro uses Skia's `src/` directly via the "react-native" field in package.json.
patchFile('node_modules/@shopify/react-native-skia/src/external/reanimated/ReanimatedProxy.ts', [
    [
        'throw new OptionalDependencyNotInstalledError("react-native-reanimated");',
        'return new Proxy({}, { get: () => () => ({}) }) as any; // Patched: Dummy object to prevent Skia crash',
    ],
]);

// 4. react-native-worklets-core: Always apply the React Gradle plugin so Codegen JNI
//    artifacts are generated consistently on RN 0.84 (new architecture default).
patchFile('node_modules/react-native-worklets-core/android/build.gradle', [
    [
        'if (isNewArchitectureEnabled()) {\n    apply plugin: "com.facebook.react"\n}',
        'apply plugin: "com.facebook.react"',
    ],
]);

console.log('[postinstall-patches] Done.');
