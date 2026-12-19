/**
 * Capacitor Android configuration for packaging Colin Trading Desk Console as a
 * standalone Google Pixel / Android APK with WebView worker & foreground support.
 *
 * Sync commands (run locally after `npm run build`):
 *   npm install @capacitor/core @capacitor/cli @capacitor/android @capawesome-team/capacitor-android-foreground-service
 *   npx cap add android
 *   npx cap sync android
 */
const config = {
  appId: 'com.colin.quantdesk',
  appName: 'Colin Trading Desk',
  webDir: 'dist',
  server: {
    androidScheme: 'https',
    cleartext: true, // Enables optional LAN Wi-Fi ws:// / http:// connection to local PC bridge
  },
  android: {
    allowMixedContent: true,
    backgroundColor: '#020617',
    captureInput: true,
    webContentsDebuggingEnabled: false,
  },
};

export default config;
