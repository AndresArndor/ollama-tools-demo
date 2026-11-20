import local.ollama.chat.ConnectionConfig;
import local.ollama.chat.LoginBootstrap;

public final class ConnectionConfigTest {
    private static void check(boolean condition) { if (!condition) throw new AssertionError(); }
    public static void main(String[] args) {
        check(ConnectionConfig.normalize("192.168.1.10:8080").equals("http://192.168.1.10:8080/"));
        check(ConnectionConfig.normalize(" https://chat.example.org/ ").equals("https://chat.example.org/"));
        check(ConnectionConfig.normalize("http://[::1]:8080").equals("http://[::1]:8080/"));
        for (String invalid : new String[]{"", "file:///etc/passwd", "javascript:alert(1)",
                "https://user:password@host", "http://host:99999", "http://host:0", "http://host/app",
                "http://host?token=secret", "http://host/#token", "http://bad host"}) {
            try { ConnectionConfig.normalize(invalid); throw new AssertionError(invalid); }
            catch (IllegalArgumentException expected) { }
        }
        check(ConnectionConfig.sameOrigin("http://server:8080/", "http://server:8080/api/chats"));
        check(ConnectionConfig.sameOrigin("https://server/", "https://SERVER:443/"));
        check(!ConnectionConfig.sameOrigin("http://server:8080/", "http://server.evil:8080/"));
        check(!ConnectionConfig.sameOrigin("http://server:8080/", "http://server:8081/"));
        check(!ConnectionConfig.sameOrigin("https://server/", "http://server/"));
        check(!ConnectionConfig.sameOrigin("https://server/", "https://u:p@server/"));
        String dangerous="секрет</script><script>alert(1)</script>";
        String html=LoginBootstrap.inject("<html><head><script src='app.js'></script></head></html>",dangerous);
        check(!html.contains(dangerous));
        check(html.indexOf("localStorage.setItem")<html.indexOf("src='app.js'"));
        check(html.contains(java.util.Base64.getEncoder().encodeToString(dangerous.getBytes(java.nio.charset.StandardCharsets.UTF_8))));
        try {LoginBootstrap.inject("not html","token");throw new AssertionError();}
        catch(IllegalArgumentException expected) { }
        System.out.println("Connection URL and origin checks passed.");
    }
}
