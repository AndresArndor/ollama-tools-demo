package local.ollama.chat;

import java.net.URI;
import java.util.Locale;

/** Pure Java validation shared with host-side checks. */
public final class ConnectionConfig {
    public static String normalize(String input) {
        String text = input.trim();
        if (text.isEmpty()) throw new IllegalArgumentException("Enter your Linux PC's server address.");
        if (!text.contains("://")) text = "http://" + text;
        try {
            URI uri = new URI(text);
            String scheme = uri.getScheme().toLowerCase(Locale.ROOT);
            if (!(scheme.equals("http") || scheme.equals("https")) || uri.getHost() == null)
                throw new IllegalArgumentException("Use an HTTP or HTTPS server address.");
            if (uri.getRawUserInfo() != null || uri.getRawQuery() != null || uri.getRawFragment() != null)
                throw new IllegalArgumentException("Enter only the server address; put the access token in its own field.");
            if (uri.getPath() != null && !uri.getPath().isEmpty() && !uri.getPath().equals("/"))
                throw new IllegalArgumentException("Use the server root address, for example http://192.168.1.10:8080.");
            if (uri.getPort() == 0 || uri.getPort() > 65535 || uri.getPort() < -1)
                throw new IllegalArgumentException("The port must be between 1 and 65535.");
            return new URI(scheme, null, uri.getHost(), uri.getPort(), "/", null, null).toASCIIString();
        } catch (java.net.URISyntaxException ex) {
            throw new IllegalArgumentException("That server address is not valid.");
        }
    }

    public static boolean sameOrigin(String base, String candidate) {
        try {
            URI a = new URI(base), b = new URI(candidate);
            int ap = a.getPort() < 0 ? ("https".equalsIgnoreCase(a.getScheme()) ? 443 : 80) : a.getPort();
            int bp = b.getPort() < 0 ? ("https".equalsIgnoreCase(b.getScheme()) ? 443 : 80) : b.getPort();
            return a.getScheme().equalsIgnoreCase(b.getScheme()) && a.getHost() != null &&
                    a.getHost().equalsIgnoreCase(b.getHost()) && ap == bp && b.getRawUserInfo() == null;
        } catch (Exception ex) { return false; }
    }
}
