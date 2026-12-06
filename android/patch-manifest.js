// Runs after "npx cap sync android": lets PL Stats appear in Android's Share menu
// for screenshots (and text) shared from bookmaker apps.
const fs = require("fs");
const path = "android/app/src/main/AndroidManifest.xml";
let xml = fs.readFileSync(path, "utf8");
if (!xml.includes("de.mindlib.sendIntent.SendIntentActivity")) {
  const activity = `
        <activity
            android:name="de.mindlib.sendIntent.SendIntentActivity"
            android:label="@string/app_name"
            android:exported="true"
            android:theme="@style/AppTheme.NoActionBar">
            <intent-filter>
                <action android:name="android.intent.action.SEND" />
                <category android:name="android.intent.category.DEFAULT" />
                <data android:mimeType="image/*" />
                <data android:mimeType="text/plain" />
            </intent-filter>
            <intent-filter>
                <action android:name="android.intent.action.SEND_MULTIPLE" />
                <category android:name="android.intent.category.DEFAULT" />
                <data android:mimeType="image/*" />
            </intent-filter>
        </activity>
`;
  xml = xml.replace("</application>", activity + "    </application>");
  fs.writeFileSync(path, xml);
  console.log("Share menu entry added to AndroidManifest.xml");
} else console.log("Share menu entry already present");

// Use the same signing key for every build, so new versions install over the old one
// (no uninstall, so saved bets are kept). This is a standard Android *debug* key.
const os = require("os"), pathm = require("path");
const dest = pathm.join(os.homedir(), ".android", "debug.keystore");
fs.mkdirSync(pathm.dirname(dest), {recursive: true});
fs.copyFileSync("debug.keystore", dest);
console.log("Stable signing key installed");
