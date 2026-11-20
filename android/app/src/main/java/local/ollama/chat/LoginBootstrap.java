package local.ollama.chat;

import java.nio.charset.StandardCharsets;
import java.util.Base64;

/** ASCII-only token bootstrap; raw credentials never become executable HTML. */
public final class LoginBootstrap {
    public static String inject(String html, String token) {
        if (!html.contains("<head>")) throw new IllegalArgumentException("This is not a compatible chat page.");
        String encoded = Base64.getEncoder().encodeToString(token.getBytes(StandardCharsets.UTF_8));
        String script = "<script>localStorage.setItem('ollamaToken',new TextDecoder().decode(Uint8Array.from(atob('"
            + encoded + "'),c=>c.charCodeAt(0))));</script>";
        return html.replace("<head>", "<head>" + script);
    }
}
