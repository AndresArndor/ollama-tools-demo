package local.ollama.chat;

import android.Manifest;
import android.app.Activity;
import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothServerSocket;
import android.bluetooth.BluetoothSocket;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.Build;
import android.os.Bundle;
import android.util.Base64;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.UUID;

/** Foreground, text-only SPP bridge from the Samsung Java ME client to Ollama Chat. */
public final class BluetoothRelayActivity extends Activity {
    private static final int PERMISSION_REQUEST = 41;
    private static final UUID SPP = UUID.fromString("00001101-0000-1000-8000-00805F9B34FB");
    private volatile boolean stopping;
    private volatile BluetoothServerSocket serverSocket;
    private volatile BluetoothSocket activeSocket;
    private String server = "", token = "";
    private TextView status, transcript;
    private Button startButton;

    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private void setStatus(String text) { runOnUiThread(() -> status.setText(text)); }
    private void append(String text) { runOnUiThread(() -> { transcript.append(text + "\n\n"); }); }

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        server = getIntent().getStringExtra("server"); token = getIntent().getStringExtra("token");
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setPadding(dp(16),dp(16),dp(16),dp(16));
        TextView title = new TextView(this); title.setText("Samsung Bluetooth text bridge"); title.setTextSize(20); root.addView(title);
        status = new TextView(this); status.setText("Start the bridge, then connect from the Samsung phone."); status.setPadding(0,dp(12),0,dp(12)); root.addView(status);
        startButton = new Button(this); startButton.setText("Start Bluetooth bridge"); startButton.setOnClickListener(v -> startBridge()); root.addView(startButton);
        ScrollView scroll = new ScrollView(this); transcript = new TextView(this); transcript.setTextIsSelectable(true); transcript.setPadding(dp(4),dp(8),dp(4),dp(8)); scroll.addView(transcript);
        root.addView(scroll,new LinearLayout.LayoutParams(-1,0,1));
        Button close = new Button(this); close.setText("Close bridge"); close.setOnClickListener(v -> finish()); root.addView(close);
        setContentView(root);
    }

    private void startBridge() {
        if (Build.VERSION.SDK_INT >= 31) {
            String[] needed = {Manifest.permission.BLUETOOTH_CONNECT, Manifest.permission.BLUETOOTH_ADVERTISE};
            boolean missing = false;
            for (String permission : needed) if (checkSelfPermission(permission) != PackageManager.PERMISSION_GRANTED) missing = true;
            if (missing) { requestPermissions(needed, PERMISSION_REQUEST); return; }
        }
        BluetoothAdapter adapter = BluetoothAdapter.getDefaultAdapter();
        if (adapter == null) { setStatus("This Android phone has no Bluetooth radio."); return; }
        try {
            if (!adapter.isEnabled()) { setStatus("Turn on Bluetooth in Android Settings, then start the bridge again."); return; }
            stopping = false; startButton.setEnabled(false);
            Intent discoverable = new Intent(BluetoothAdapter.ACTION_REQUEST_DISCOVERABLE);
            discoverable.putExtra(BluetoothAdapter.EXTRA_DISCOVERABLE_DURATION, 600);
            startActivity(discoverable);
            new Thread(this::acceptLoop, "samsung-bluetooth-bridge").start();
            setStatus("Waiting for a paired Samsung phone over Bluetooth SPP…");
        } catch (SecurityException ex) { setStatus("Allow Bluetooth access, then start the bridge again."); startButton.setEnabled(true); }
    }

    @Override public void onRequestPermissionsResult(int request, String[] permissions, int[] results) {
        super.onRequestPermissionsResult(request, permissions, results);
        if (request == PERMISSION_REQUEST) {
            boolean granted = results.length > 0;
            for (int result : results) granted &= result == PackageManager.PERMISSION_GRANTED;
            if (granted) startBridge(); else setStatus("Bluetooth permission was not granted.");
        }
    }

    private void acceptLoop() {
        try {
            BluetoothAdapter adapter = BluetoothAdapter.getDefaultAdapter();
            serverSocket = adapter.listenUsingRfcommWithServiceRecord("Ollama Chat Text", SPP);
            while (!stopping) {
                BluetoothSocket socket = serverSocket.accept();
                if (stopping) { socket.close(); break; }
                activeSocket = socket;
                serve(socket);
                activeSocket = null;
            }
        } catch (SecurityException ex) { setStatus("Bluetooth permission is missing. Reopen the bridge and allow it."); }
        catch (IOException ex) { if (!stopping) setStatus("Bluetooth listener stopped: " + safeMessage(ex)); }
        finally { closeServer(); runOnUiThread(() -> startButton.setEnabled(true)); }
    }

    private void serve(BluetoothSocket socket) {
        try (BluetoothSocket peer = socket;
             BufferedReader input = new BufferedReader(new InputStreamReader(peer.getInputStream(), StandardCharsets.UTF_8));
             BufferedWriter output = new BufferedWriter(new OutputStreamWriter(peer.getOutputStream(), StandardCharsets.UTF_8))) {
            output.write("HELLO OLLAMA-BT-1\n"); output.flush();
            String chatId = createChat();
            setStatus("Connected. Text chat is ready.");
            String line;
            while (!stopping && (line = input.readLine()) != null) {
                if (line.equals("BYE")) break;
                if (!line.startsWith("Q ")) { writeLine(output, "ERR Expected Q followed by a message."); continue; }
                String question = line.substring(2).trim();
                if (question.isEmpty() || question.length() > 2000) { writeLine(output, "ERR Message must contain 1 to 2000 characters."); continue; }
                append("You: " + question); setStatus("Ollama is thinking…");
                try {
                    String answer = sendMessage(chatId, question);
                    append("Ollama: " + answer); writeAnswer(output, answer); setStatus("Connected. Ready for another message.");
                } catch (Exception ex) {
                    String message = safeMessage(ex); append("Bridge error: " + message); writeLine(output, "ERR " + oneLine(message));
                    setStatus("Request failed: " + message);
                }
            }
        } catch (IOException ex) { if (!stopping) setStatus("Samsung Bluetooth connection ended."); }
        catch (Exception ex) { if (!stopping) setStatus("Could not start the chat: " + safeMessage(ex)); }
    }

    private String createChat() throws Exception {
        HttpURLConnection c = open(server + "api/config", "GET");
        JSONObject config;
        try { config = new JSONObject(readBody(c)); } finally { c.disconnect(); }
        String model = config.optString("default_model", "");
        if (model.isEmpty()) throw new IOException("Chat server did not report a default model.");
        JSONObject body = new JSONObject(); body.put("model", model); body.put("thinking", "auto");
        body.put("router_disabled", false); body.put("tools_disabled", false);
        c = open(server + "api/chats", "POST");
        try {
            c.setDoOutput(true); c.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            try (java.io.OutputStream out = c.getOutputStream()) { out.write(body.toString().getBytes(StandardCharsets.UTF_8)); }
            JSONObject created = new JSONObject(readBody(c));
            return created.getString("id");
        } finally { c.disconnect(); }
    }

    private String sendMessage(String chatId, String question) throws Exception {
        HttpURLConnection c = open(server + "api/chats/" + chatId + "/messages", "POST");
        try {
            c.setDoOutput(true); c.setRequestProperty("Content-Type", "application/json; charset=utf-8");
            c.setRequestProperty("Idempotency-Key", "bt-" + UUID.randomUUID().toString().replace("-", ""));
            JSONObject body = new JSONObject(); body.put("message", question);
            try (java.io.OutputStream out = c.getOutputStream()) { out.write(body.toString().getBytes(StandardCharsets.UTF_8)); }
            int code = c.getResponseCode();
            if (code < 200 || code >= 300) throw new IOException(readBody(c));
            StringBuilder answer = new StringBuilder();
            try (BufferedReader stream = new BufferedReader(new InputStreamReader(c.getInputStream(), StandardCharsets.UTF_8))) {
                String row;
                while ((row = stream.readLine()) != null) {
                    if (row.length() > 2_000_000) throw new IOException("Chat stream line is unexpectedly long.");
                    JSONObject event = new JSONObject(row); String type = event.optString("type", "");
                    Object data = event.opt("data");
                    if ("content".equals(type) && data instanceof String) answer.append((String)data);
                    if ("error".equals(type) || "cancelled".equals(type))
                        throw new IOException(data instanceof JSONObject ? ((JSONObject)data).optString("message", "Generation failed.") : "Generation failed.");
                    if ("done".equals(type)) {
                        if (data instanceof JSONObject && !((JSONObject)data).optBoolean("success", false))
                            throw new IOException(((JSONObject)data).optString("message", "Generation did not complete."));
                        return answer.toString().trim();
                    }
                }
            }
            throw new IOException("The chat stream ended before a complete reply arrived.");
        } finally { c.disconnect(); }
    }

    private HttpURLConnection open(String url, String method) throws IOException {
        HttpURLConnection c = (HttpURLConnection)new URL(url).openConnection();
        c.setRequestMethod(method); c.setConnectTimeout(8000); c.setReadTimeout(30000); c.setInstanceFollowRedirects(false);
        c.setRequestProperty("Accept-Encoding", "identity");
        c.setRequestProperty("X-Ollama-Token", Base64.encodeToString(token.getBytes(StandardCharsets.UTF_8), Base64.NO_WRAP));
        return c;
    }

    private String readBody(HttpURLConnection c) throws IOException {
        int code = c.getResponseCode();
        java.io.InputStream stream = code >= 400 ? c.getErrorStream() : c.getInputStream();
        if (stream == null) throw new IOException("Chat server returned HTTP " + code + ".");
        try (java.io.InputStream in = stream; java.io.ByteArrayOutputStream bytes = new java.io.ByteArrayOutputStream()) {
            byte[] buffer = new byte[4096]; int n;
            while ((n = in.read(buffer)) != -1) { bytes.write(buffer, 0, n); if (bytes.size() > 1_000_000) throw new IOException("Chat server response is too large."); }
            String text = bytes.toString("UTF-8");
            if (code < 200 || code >= 300) throw new IOException("Chat server returned HTTP " + code + ": " + text);
            return text;
        }
    }

    private void writeAnswer(BufferedWriter output, String answer) throws IOException {
        String text = answer.replace("\r", " ").replace("\n", " ").trim();
        if (text.isEmpty()) { writeLine(output, "ERR Ollama returned an empty reply."); return; }
        for (int start = 0; start < text.length();) {
            int end = Math.min(start + 120, text.length());
            if (end < text.length() && Character.isHighSurrogate(text.charAt(end - 1))) end--;
            writeLine(output, "A+ " + text.substring(start, end)); start = end;
        }
        writeLine(output, "DONE");
    }
    private void writeLine(BufferedWriter output, String line) throws IOException { output.write(oneLine(line)); output.write('\n'); output.flush(); }
    private String oneLine(String text) { return text == null ? "Unknown error" : text.replace('\r',' ').replace('\n',' ').trim(); }
    private String safeMessage(Exception ex) { return ex.getMessage() == null ? ex.getClass().getSimpleName() : oneLine(ex.getMessage()); }

    private void closeServer() {
        BluetoothServerSocket listener = serverSocket; serverSocket = null;
        if (listener != null) try { listener.close(); } catch (IOException ignored) { }
        BluetoothSocket peer = activeSocket; activeSocket = null;
        if (peer != null) try { peer.close(); } catch (IOException ignored) { }
    }
    @Override protected void onDestroy() { stopping = true; closeServer(); super.onDestroy(); }
}
