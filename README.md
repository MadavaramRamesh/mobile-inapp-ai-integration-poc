# Schueco App POC

React Native Android app for on-device component detection and annotated image preview.

## 1. Debug vs Release (Important)

| Type | Built for | Needs Metro | USB needed after install | Performance |
|---|---|---|---|---|
| Debug APK | development/testing | Yes | Usually yes (or wireless debugging) | Slowest |
| Release APK | demo/distribution | No | No | Fastest |

Notes:
- `npm run android` installs/runs **debug** build.
- If you want to use the app on phone without cable, install **release APK**.

## 2. Environment Prerequisites

- Node.js + npm
- Java 17+ / 21
- Android SDK + platform tools
- Android device with Developer Options enabled (for dev mode)

Quick checks:

```bash
node -v
npm -v
java -version
adb version
```

## 3. Install Dependencies

```bash
npm install
```

## 4. Development Run (Debug)

Terminal 1:

```bash
npm start
```

Terminal 2:

```bash
npm run android
```

This uses the debug variant and requires Metro.

## 5. Build APKs

From project root:

```bash
cd android
./gradlew :app:assembleDebug :app:assembleRelease
```

Generated files:

- Debug APK: `android/app/build/outputs/apk/debug/app-debug.apk`
- Release APK: `android/app/build/outputs/apk/release/app-release.apk`

Current built artifacts in this workspace:

- `app-debug.apk` size: ~254 MB
- `app-release.apk` size: ~189 MB

Checksums:

```text
b739f2271a407d8631f033dfa138202270148312a0aceec02edc0a621c1109be  app-debug.apk
8cdafaa66a77389c948c1aa4c56a0fc94d3f1d42ad149594dc6e207a84a7ebfc  app-release.apk
```

## 6. Install APK on Phone Without USB Cable

Recommended flow:

1. Build release APK (`app-release.apk`).
2. Transfer APK to phone via Drive/WhatsApp/Telegram/Email/local network.
3. On phone, open APK from Files app.
4. If prompted, enable `Install unknown apps` for that app.
5. Install.

After install:
- Release APK runs standalone (no Metro, no USB).

## 7. Current Signing Status

In current `android/app/build.gradle`, release is signed with debug keystore:

```gradle
release {
    signingConfig signingConfigs.debug
}
```

That is acceptable for internal testing, but not for production distribution.

## 8. Production Release Signing Setup

### 8.1 Generate a keystore

Run from `android/app`:

```bash
keytool -genkeypair -v \
  -storetype PKCS12 \
  -keystore schueco-release-key.keystore \
  -alias schueco-key-alias \
  -keyalg RSA \
  -keysize 2048 \
  -validity 10000
```

### 8.2 Add secrets to `~/.gradle/gradle.properties`

```properties
SCHUECO_UPLOAD_STORE_FILE=schueco-release-key.keystore
SCHUECO_UPLOAD_KEY_ALIAS=schueco-key-alias
SCHUECO_UPLOAD_STORE_PASSWORD=your_store_password
SCHUECO_UPLOAD_KEY_PASSWORD=your_key_password
```

### 8.3 Update `android/app/build.gradle`

Add release signing config and use it in `release` build type:

```gradle
signingConfigs {
    debug {
        storeFile file('debug.keystore')
        storePassword 'android'
        keyAlias 'androiddebugkey'
        keyPassword 'android'
    }
    release {
        if (project.hasProperty('SCHUECO_UPLOAD_STORE_FILE')) {
            storeFile file(SCHUECO_UPLOAD_STORE_FILE)
            storePassword SCHUECO_UPLOAD_STORE_PASSWORD
            keyAlias SCHUECO_UPLOAD_KEY_ALIAS
            keyPassword SCHUECO_UPLOAD_KEY_PASSWORD
        }
    }
}

buildTypes {
    debug {
        signingConfig signingConfigs.debug
    }
    release {
        signingConfig signingConfigs.release
        minifyEnabled false
        proguardFiles getDefaultProguardFile("proguard-android.txt"), "proguard-rules.pro"
    }
}
```

Then build:

```bash
cd android
./gradlew :app:assembleRelease
```

## 9. Play Store Build (AAB)

For Play Store upload, generate bundle:

```bash
cd android
./gradlew :app:bundleRelease
```

Output:
- `android/app/build/outputs/bundle/release/app-release.aab`

## 10. Versioning for New Releases

Update in `android/app/build.gradle`:

```gradle
defaultConfig {
    versionCode 2
    versionName "1.1"
}
```

Rules:
- Increase `versionCode` for every release.
- Update `versionName` for human-readable version.

## 11. Useful Commands

```bash
# Clean Android build
cd android && ./gradlew clean

# Build only debug APK
cd android && ./gradlew :app:assembleDebug

# Build only release APK
cd android && ./gradlew :app:assembleRelease

# List connected devices
adb devices -l
```

## 12. Troubleshooting

### INSTALL_FAILED_INSUFFICIENT_STORAGE

- Free phone storage.
- Uninstall old app version.
- Retry install.

### Debug app opens but cannot load JS

- Ensure Metro is running: `npm start`
- Ensure device can connect to Metro (USB reverse/wireless debugging)

### Build cache issues

```bash
cd android
./gradlew clean
```

## 13. Current Project Notes

- Hermes is enabled (`hermesEnabled=true`).
- `newArchEnabled=false` is present in `android/gradle.properties`; RN 0.84 warns that this flag is no longer supported and new architecture is enabled by default.
