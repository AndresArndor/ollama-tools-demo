package local.ollama.chat;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.net.http.SslError;
import android.os.Bundle;
import android.text.InputType;
import android.util.Base64;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.webkit.*;
import android.widget.*;
import java.io.*;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.*;

public final class MainActivity extends Activity {
    private static final int PICK_FILES = 10;
    private CredentialStore store;
    private WebView web;
    private ProgressBar progress;
    private LinearLayout errorPanel;
    private TextView errorText, addressLabel;
    private volatile String server = "", accessToken = "";
    private ValueCallback<Uri[]> fileCallback;
    private boolean destroyed;
    private volatile int connectionVersion;

    private int dp(int n) { return Math.round(n * getResources().getDisplayMetrics().density); }
    private Button button(String title) { Button b = new Button(this); b.setText(title); b.setAllCaps(false); return b; }
    private void note(String text) { Toast.makeText(this, text, Toast.LENGTH_LONG).show(); }
    private boolean trusted(String url) { return !server.isEmpty() && ConnectionConfig.sameOrigin(server, url); }

    @Override public void onCreate(Bundle saved) {
        super.onCreate(saved);
        if (android.os.Build.VERSION.SDK_INT >= 30) getWindow().setDecorFitsSystemWindows(false);
        store = new CredentialStore(this);
        LinearLayout root = new LinearLayout(this); root.setOrientation(LinearLayout.VERTICAL); root.setBackgroundColor(Color.rgb(17,24,32));
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            if (android.os.Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets bars = insets.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout() | WindowInsets.Type.ime());
                v.setPadding(bars.left, bars.top, bars.right, bars.bottom);
                return WindowInsets.CONSUMED;
            }
            return insets;
        });
        LinearLayout bar = new LinearLayout(this); bar.setGravity(android.view.Gravity.CENTER_VERTICAL); bar.setPadding(dp(8),0,dp(4),0);
        addressLabel = new TextView(this); addressLabel.setText("Ollama Chat"); addressLabel.setTextColor(Color.WHITE); addressLabel.setTextSize(14); addressLabel.setSingleLine(true); addressLabel.setEllipsize(android.text.TextUtils.TruncateAt.MIDDLE);
        bar.addView(addressLabel, new LinearLayout.LayoutParams(0,dp(44),1));
        Button reconnect = button("↻"); reconnect.setContentDescription("Reconnect to chat"); reconnect.setMinWidth(0); reconnect.setMinimumWidth(0);
        reconnect.setOnClickListener(v -> syncTokenThen(this::connect)); bar.addView(reconnect,new LinearLayout.LayoutParams(dp(48),dp(44)));
        Button settings = button("Connection"); settings.setOnClickListener(v -> syncTokenThen(this::showConnection));
        bar.addView(settings,new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT,dp(44)));
        Button bluetooth = button("Bluetooth"); bluetooth.setOnClickListener(v -> syncTokenThen(() -> {
            if (server.isEmpty()) { showConnection(); return; }
            Intent relay = new Intent(this, BluetoothRelayActivity.class);
            relay.putExtra("server", server); relay.putExtra("token", accessToken);
            startActivity(relay);
        }));
        bar.addView(bluetooth,new LinearLayout.LayoutParams(ViewGroup.LayoutParams.WRAP_CONTENT,dp(44)));
        root.addView(bar);
        progress = new ProgressBar(this,null,android.R.attr.progressBarStyleHorizontal); progress.setMax(100); root.addView(progress,new LinearLayout.LayoutParams(-1,dp(2)));
        FrameLayout frame = new FrameLayout(this); root.addView(frame,new LinearLayout.LayoutParams(-1,0,1));
        try { web = new WebView(this); }
        catch (RuntimeException ex) {
            TextView unavailable=new TextView(this);unavailable.setTextColor(Color.WHITE);unavailable.setTextSize(18);unavailable.setPadding(dp(24),dp(24),dp(24),dp(24));
            unavailable.setText("Android System WebView is unavailable. Enable or update it in Android settings, then reopen Ollama Chat.");
            frame.addView(unavailable);setContentView(root);return;
        }
        web.setBackgroundColor(Color.rgb(17,24,32)); frame.addView(web,new FrameLayout.LayoutParams(-1,-1));
        WebSettings config = web.getSettings(); config.setJavaScriptEnabled(true); config.setDomStorageEnabled(true);
        config.setAllowFileAccess(false); config.setAllowContentAccess(true); config.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        config.setSupportMultipleWindows(false); config.setJavaScriptCanOpenWindowsAutomatically(false); config.setMediaPlaybackRequiresUserGesture(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web,false);
        web.setWebViewClient(new Client()); web.setWebChromeClient(new Chrome());
        errorPanel = new LinearLayout(this); errorPanel.setOrientation(LinearLayout.VERTICAL); errorPanel.setGravity(android.view.Gravity.CENTER); errorPanel.setPadding(dp(24),dp(24),dp(24),dp(24)); errorPanel.setBackgroundColor(Color.rgb(17,24,32));
        errorText = new TextView(this); errorText.setTextColor(Color.WHITE); errorText.setTextSize(17); errorText.setGravity(android.view.Gravity.CENTER); errorPanel.addView(errorText);
        Button retry = button("Reconnect"); retry.setOnClickListener(v -> connect()); errorPanel.addView(retry);
        Button change = button("Connection settings"); change.setOnClickListener(v -> showConnection()); errorPanel.addView(change);
        frame.addView(errorPanel,new FrameLayout.LayoutParams(-1,-1)); setContentView(root);
        server = store.server();
        try { accessToken = store.token(); } catch (Exception ex) { note("Please enter your access token again in Connection settings."); }
        if (server.isEmpty()) { showError("Connect to the chat server on your Linux PC."); showConnection(); } else connect();
    }

    private void showError(String text) { errorText.setText(text); errorPanel.setVisibility(View.VISIBLE); progress.setVisibility(View.GONE); }
    private void connect() {
        if (web == null) { note("Enable or update Android System WebView, then reopen this app."); return; }
        if (server.isEmpty()) { showConnection(); return; }
        connectionVersion++; web.stopLoading(); web.clearHistory(); errorPanel.setVisibility(View.GONE); progress.setVisibility(View.VISIBLE);
        addressLabel.setText(Uri.parse(server).getAuthority()); web.loadUrl(server);
    }
    private void syncTokenThen(Runnable next) {
        if (web == null || !trusted(web.getUrl())) { if (next != null) next.run(); return; }
        final String selectedServer=server; final int version=connectionVersion;
        web.evaluateJavascript("localStorage.getItem('ollamaToken')", result -> {
            try {
                if(version!=connectionVersion || !selectedServer.equals(server))return;
                Object value = new org.json.JSONTokener(result).nextValue();
                accessToken = value instanceof String ? (String)value : "";
                store.save(server, accessToken);
            } catch (Exception ex) { /* Keep the previous saved credentials on evaluation failure. */ }
            if (next != null && !destroyed) next.run();
        });
    }
    private void showConnection() {
        LinearLayout fields = new LinearLayout(this); fields.setOrientation(LinearLayout.VERTICAL); fields.setPadding(dp(20),dp(8),dp(20),dp(4));
        TextView help = new TextView(this); help.setText("Use your Linux PC's network address. The PC and Ollama must be running. You can change these settings at any time."); fields.addView(help);
        EditText address = new EditText(this); address.setHint("http://192.168.1.10:8080"); address.setSingleLine(true); address.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_URI); address.setText(server); fields.addView(address);
        EditText token = new EditText(this); token.setHint("Access token (blank if not required)"); token.setSingleLine(true); token.setInputType(InputType.TYPE_CLASS_TEXT|InputType.TYPE_TEXT_VARIATION_PASSWORD); token.setText(accessToken); token.setImportantForAutofill(View.IMPORTANT_FOR_AUTOFILL_NO); fields.addView(token);
        CheckBox show = new CheckBox(this); show.setText("Show access token"); show.setOnCheckedChangeListener((b,checked) -> { token.setInputType(InputType.TYPE_CLASS_TEXT|(checked?InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD:InputType.TYPE_TEXT_VARIATION_PASSWORD)); token.setSelection(token.length()); }); fields.addView(show);
        TextView status = new TextView(this); fields.addView(status);
        AlertDialog dialog = new AlertDialog.Builder(this).setTitle("Connection settings").setView(fields)
            .setPositiveButton("Save & connect",null).setNeutralButton("Test",null).setNegativeButton("Cancel",null).create();
        dialog.setOnShowListener(d -> {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener(v -> {
                try {
                    String nextServer = ConnectionConfig.normalize(address.getText().toString()), nextToken=token.getText().toString().trim();
                    store.save(nextServer,nextToken); connectionVersion++; server=nextServer;accessToken=nextToken; dialog.dismiss(); connect();
                } catch (Exception ex) { status.setText(ex instanceof IllegalArgumentException?ex.getMessage():"Could not save credentials on this device. Please try again."); }
            });
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setOnClickListener(v -> {
                try {
                    String checkServer=ConnectionConfig.normalize(address.getText().toString()), checkToken=token.getText().toString().trim();
                    status.setText("Checking server and access token…"); dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setEnabled(false);
                    new Thread(() -> {
                        String message;
                        HttpURLConnection c=null;
                        try {
                            c=open(checkServer+"api/config",checkToken); int code=c.getResponseCode();
                            if(code==200){
                                ByteArrayOutputStream bytes=new ByteArrayOutputStream();
                                try(InputStream stream=c.getInputStream()){byte[] buffer=new byte[4096];int n;while((n=stream.read(buffer))!=-1){bytes.write(buffer,0,n);if(bytes.size()>1024*1024)throw new IOException("Unexpected response size");}}
                                org.json.JSONObject config=new org.json.JSONObject(bytes.toString("UTF-8"));
                                message=config.has("models")&&config.has("default_model")?"Connected. Server and login are working.":"This server does not look like Ollama Chat. Check its address.";
                            }else message=code==401?"Access token rejected. Check it and try again.":"Server returned HTTP "+code+". Check the address.";
                        }
                        catch (Exception ex) { message="Cannot connect. Check the address, Wi-Fi/VPN, and whether the PC server is running."; }
                        finally { if(c!=null)c.disconnect(); }
                        final String text=message;
                        runOnUiThread(() -> {if(!destroyed&&dialog.isShowing()){status.setText(text);dialog.getButton(AlertDialog.BUTTON_NEUTRAL).setEnabled(true);}});
                    },"connection-test").start();
                } catch (IllegalArgumentException ex) { status.setText(ex.getMessage()); }
            });
        }); dialog.show();
    }

    private HttpURLConnection open(String url, String token) throws IOException {
        HttpURLConnection c=(HttpURLConnection)new URL(url).openConnection(); c.setInstanceFollowRedirects(false); c.setConnectTimeout(5000); c.setReadTimeout(15000);
        c.setRequestProperty("Accept-Encoding","identity");
        c.setRequestProperty("X-Ollama-Token",Base64.encodeToString(token.getBytes(StandardCharsets.UTF_8),Base64.NO_WRAP)); return c;
    }
    private final class Client extends WebViewClient {
        @Override public boolean shouldOverrideUrlLoading(WebView view,WebResourceRequest request) {
            String url=request.getUrl().toString();
            if (!request.isForMainFrame()) return false;
            if (trusted(url)) return false;
            if ("http".equals(request.getUrl().getScheme())||"https".equals(request.getUrl().getScheme())) {
                try { startActivity(new Intent(Intent.ACTION_VIEW,request.getUrl())); }
                catch (ActivityNotFoundException ex) { note("No application can open this link."); }
            } else note("This link cannot be opened here.");
            return true;
        }
        @Override public WebResourceResponse shouldInterceptRequest(WebView view,WebResourceRequest request) {
            if(!request.isForMainFrame()||!"GET".equals(request.getMethod())||!trusted(request.getUrl().toString()))return null;
            final String selectedServer=server, selectedToken=accessToken; final int version=connectionVersion;
            HttpURLConnection c=null;
            try {
                c=open(request.getUrl().toString(),selectedToken); int code=c.getResponseCode();
                if(code!=200)throw new IOException(code==401?"Access token rejected. Open Connection settings.":"Server returned HTTP "+code+". Check Connection settings.");
                String mime=c.getContentType(); if(mime==null||!mime.toLowerCase(Locale.ROOT).contains("text/html"))throw new IOException("This address did not return the chat page. Check Connection settings.");
                ByteArrayOutputStream bytes=new ByteArrayOutputStream(); byte[] buffer=new byte[8192];
                try(InputStream stream=c.getInputStream()){int n;while((n=stream.read(buffer))!=-1){bytes.write(buffer,0,n);if(bytes.size()>2*1024*1024)throw new IOException("The server page is unexpectedly large.");}}
                String html=bytes.toString("UTF-8");
                html=LoginBootstrap.inject(html,selectedToken);
                return new WebResourceResponse("text/html","UTF-8",200,"OK",Collections.singletonMap("Cache-Control","no-store"),new ByteArrayInputStream(html.getBytes(StandardCharsets.UTF_8)));
            } catch(Exception ex) {
                final String message=ex instanceof javax.net.ssl.SSLException?"Secure connection failed. Check the server certificate and address.":ex.getMessage()==null?"Cannot reach the server. Check your connection settings.":ex.getMessage();
                runOnUiThread(() -> {if(!destroyed&&version==connectionVersion&&server.equals(selectedServer))showError(message);});
                return new WebResourceResponse("text/html","UTF-8",new ByteArrayInputStream("<html><body></body></html>".getBytes(StandardCharsets.UTF_8)));
            } finally { if(c!=null)c.disconnect(); }
        }
        @Override public void onReceivedError(WebView v,WebResourceRequest r,WebResourceError e) {if(r.isForMainFrame()&&trusted(r.getUrl().toString()))showError("Cannot reach the chat server. Check the PC and network, then reconnect.");}
        @Override public void onReceivedHttpError(WebView v,WebResourceRequest r,WebResourceResponse response) {if(r.isForMainFrame())showError("Server returned HTTP "+response.getStatusCode()+". Check Connection settings.");}
        @Override public void onReceivedSslError(WebView v,SslErrorHandler handler,SslError error) {handler.cancel();showError("The server certificate could not be verified. Check the HTTPS address.");}
        @Override public void onPageFinished(WebView v,String url) {progress.setVisibility(View.GONE);}
    }
    private final class Chrome extends WebChromeClient {
        @Override public void onProgressChanged(WebView view,int value){progress.setProgress(value);}
        @Override public boolean onShowFileChooser(WebView view,ValueCallback<Uri[]> callback,FileChooserParams params) {
            if (fileCallback != null) fileCallback.onReceiveValue(null);
            fileCallback = callback;
            Set<String> types = new LinkedHashSet<>();
            for (String group : params.getAcceptTypes()) {
                if (group == null) continue;
                for (String entry : group.split(",")) {
                    String type = entry.trim().toLowerCase(Locale.ROOT);
                    if (type.startsWith(".")) {
                        type = MimeTypeMap.getSingleton().getMimeTypeFromExtension(type.substring(1));
                    }
                    if (type != null && type.matches("(?:[a-z0-9!#$&^_.+-]+|\\*)/(?:[a-z0-9!#$&^_.+-]+|\\*)")) {
                        types.add(type);
                    }
                }
            }

            Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            intent.addCategory(Intent.CATEGORY_OPENABLE);
            String primary = "*/*";
            if (types.size() == 1) {
                primary = types.iterator().next();
            } else if (!types.isEmpty() && !types.contains("*/*")) {
                String family = types.iterator().next().split("/", 2)[0] + "/";
                if (types.stream().allMatch(type -> type.startsWith(family))) primary = family + "*";
                if (!types.contains(primary)) {
                    intent.putExtra(Intent.EXTRA_MIME_TYPES, types.toArray(new String[0]));
                }
            }
            intent.setType(primary);
            intent.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
            try {
                startActivityForResult(Intent.createChooser(intent, "Choose attachment"), PICK_FILES);
            } catch (ActivityNotFoundException ex) {
                fileCallback.onReceiveValue(null);
                fileCallback = null;
                note("No compatible file picker is available on this device.");
            }
            return true;
        }
        @Override public boolean onJsAlert(WebView v,String url,String message,JsResult result){new AlertDialog.Builder(MainActivity.this).setMessage(message).setPositiveButton("OK",(d,w)->result.confirm()).setOnCancelListener(d->result.cancel()).show();return true;}
        @Override public boolean onJsConfirm(WebView v,String url,String message,JsResult result){new AlertDialog.Builder(MainActivity.this).setMessage(message).setPositiveButton("OK",(d,w)->result.confirm()).setNegativeButton("Cancel",(d,w)->result.cancel()).setOnCancelListener(d->result.cancel()).show();return true;}
        @Override public boolean onJsPrompt(WebView v,String url,String message,String initial,JsPromptResult result){EditText field=new EditText(MainActivity.this);field.setSingleLine(true);field.setText(initial);new AlertDialog.Builder(MainActivity.this).setMessage(message).setView(field).setPositiveButton("OK",(d,w)->result.confirm(field.getText().toString())).setNegativeButton("Cancel",(d,w)->result.cancel()).setOnCancelListener(d->result.cancel()).show();return true;}
    }
    @Override protected void onActivityResult(int request,int result,Intent data){super.onActivityResult(request,result,data);if(request!=PICK_FILES||fileCallback==null)return;List<Uri> values=new ArrayList<>();if(result==RESULT_OK&&data!=null){if(data.getClipData()!=null){for(int i=0;i<data.getClipData().getItemCount();i++)values.add(data.getClipData().getItemAt(i).getUri());}else if(data.getData()!=null)values.add(data.getData());}fileCallback.onReceiveValue(values.isEmpty()?null:values.toArray(new Uri[0]));fileCallback=null;}
    @Override public void onBackPressed(){if(web==null||!trusted(web.getUrl())){moveTaskToBack(true);return;}web.evaluateJavascript("(()=>{const i=document.querySelector('#image-viewer:not(.hidden) #close-image-viewer');if(i){i.click();return true;}const h=document.querySelector('aside.open');if(h){document.querySelector('.history-toggle')?.click();return true;}return false;})()",closed->{if(!"true".equals(closed))moveTaskToBack(true);});}
    @Override protected void onPause(){syncTokenThen(null);if(web!=null)web.onPause();super.onPause();}
    @Override protected void onResume(){super.onResume();if(web!=null)web.onResume();}
    @Override protected void onDestroy(){destroyed=true;if(fileCallback!=null){fileCallback.onReceiveValue(null);fileCallback=null;}if(web!=null){web.stopLoading();web.destroy();}super.onDestroy();}
}
