// CRITICAL: This file MUST execute before any other code
// Aggressive polyfilling to prevent release build crashes

// 1. Buffer polyfill
if (typeof global.Buffer === 'undefined') {
    global.Buffer = require('buffer').Buffer;
}

// 2. Process polyfill
if (typeof global.process === 'undefined') {
    global.process = require('process');
}
if (!global.process.version) {
    global.process.version = 'v16.0.0';
}
if (!global.process.env) {
    global.process.env = {};
}

// 3. CRITICAL: util.types.isTypedArray polyfill
// This is the function that ONNX Runtime needs but doesn't exist in RN
const isTypedArrayPolyfill = (value) => {
    return ArrayBuffer.isView(value) && !(value instanceof DataView);
};

// Patch it in multiple places to ensure it's found
try {
    const util = require('util');
    if (!util.types) {
        util.types = {};
    }
    if (!util.types.isTypedArray) {
        util.types.isTypedArray = isTypedArrayPolyfill;
    }
} catch (e) {
    // util module might not exist, create it on global
    if (!global.util) {
        global.util = {};
    }
    if (!global.util.types) {
        global.util.types = {};
    }
    global.util.types.isTypedArray = isTypedArrayPolyfill;
}

// Also add to global scope directly as a fallback
if (!global.isTypedArray) {
    global.isTypedArray = isTypedArrayPolyfill;
}

console.log('[SHIMS] Polyfills loaded successfully');
