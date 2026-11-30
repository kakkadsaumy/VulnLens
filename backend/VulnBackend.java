import com.sun.net.httpserver.HttpServer;
import java.io.IOException;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * VulnLens backend (Java, no dependencies).
 *
 * 1. Splits a C/C++ source file into functions with a lexer-aware scanner: comments, string and char literals
 *    and preprocessor lines are masked first, so braces inside them cannot confuse the brace matching.
 * 2. Runs a rule-based scanner (Flawfinder-style patterns) on every function. This is the "how it is done today"
 *    baseline that the machine-learning score is shown next to.
 *
 * Run:   java VulnBackend.java 8080            (HTTP server; POST C/C++ source to /analyze, GET /health)
 *        java VulnBackend.java --file x.c      (print the JSON for one file; for testing)
 */
public class VulnBackend {

    record Rule(String id, String severity, String cwe, String message, Pattern pattern) {}

    record Hit(int line, int relLine, Rule rule, String text) {}

    record Func(String name, int startLine, int endLine, String code, List<Hit> hits) {}

    static final List<Rule> RULES = List.of(
        rule("gets", "high", "CWE-242", "gets() cannot limit input length", "\\bgets\\s*\\("),
        rule("strcpy", "high", "CWE-120", "unbounded string copy, no length check", "\\b(strcpy|strcat|stpcpy|wcscpy|wcscat|lstrcpy)\\s*\\("),
        rule("sprintf", "high", "CWE-120", "sprintf family writes without a size limit", "\\bv?sprintf\\s*\\("),
        rule("scanf", "medium", "CWE-120", "scanf family: check field widths in the format", "\\b(scanf|sscanf|fscanf|vscanf)\\s*\\("),
        rule("format-string", "medium", "CWE-134", "format string is not a literal", "\\b(printf|vprintf|syslog)\\s*\\(\\s*[A-Za-z_]"),
        rule("system", "medium", "CWE-78", "command execution, check for injection", "\\b(system|popen|execl|execlp|execle|execv|execvp|execve)\\s*\\("),
        rule("alloc-arith", "medium", "CWE-190", "arithmetic inside allocation size can overflow", "\\b(malloc|realloc|alloca)\\s*\\([^;]*[*+]"),
        rule("tmpfile", "medium", "CWE-377", "predictable temporary file name", "\\b(tmpnam|tempnam|mktemp)\\s*\\("),
        rule("memcpy", "low", "CWE-120", "copy: verify the length argument", "\\b(memcpy|memmove|strncpy|strncat|bcopy)\\s*\\("),
        rule("atoi", "low", "CWE-20", "no error checking on conversion", "\\b(atoi|atol|atoll|atof)\\s*\\("),
        rule("rand", "low", "CWE-338", "weak random number generator", "\\b(rand|srand|random)\\s*\\("),
        rule("strtok", "low", "CWE-362", "strtok keeps hidden global state", "\\bstrtok\\s*\\(")
    );

    static Rule rule(String id, String sev, String cwe, String msg, String regex) {
        return new Rule(id, sev, cwe, msg, Pattern.compile(regex));
    }

    // ------------------------------------------------------------------ masking
    /** Replace comments, string/char contents and preprocessor lines with spaces (newlines and length kept). */
    static String mask(String s) {
        char[] c = s.toCharArray();
        int n = c.length, i = 0;
        while (i < n) {
            char ch = c[i];
            if (ch == '/' && i + 1 < n && c[i + 1] == '/') {
                while (i < n && c[i] != '\n') c[i++] = ' ';
            } else if (ch == '/' && i + 1 < n && c[i + 1] == '*') {
                c[i] = ' '; c[i + 1] = ' '; i += 2;
                while (i < n && !(c[i] == '*' && i + 1 < n && c[i + 1] == '/')) {
                    if (c[i] != '\n') c[i] = ' ';
                    i++;
                }
                if (i < n) { c[i] = ' '; if (i + 1 < n) c[i + 1] = ' '; i += 2; }
            } else if (ch == '"' || ch == '\'') {
                char q = ch;
                i++;
                while (i < n && c[i] != q && c[i] != '\n') {
                    if (c[i] == '\\' && i + 1 < n) {
                        c[i] = ' '; i++;
                        if (c[i] != '\n') c[i] = ' ';
                        i++;
                        continue;
                    }
                    c[i] = ' '; i++;
                }
                if (i < n && c[i] == q) i++;
            } else if (ch == '#' && atLineStart(c, i)) {
                while (i < n) {
                    if (c[i] == '\n') {
                        int p = i - 1;
                        if (p >= 0 && s.charAt(p) == '\r') p--;
                        if (p >= 0 && s.charAt(p) == '\\') { i++; continue; }   // line continuation
                        break;
                    }
                    c[i] = ' '; i++;
                }
            } else {
                i++;
            }
        }
        return new String(c);
    }

    static boolean atLineStart(char[] c, int i) {
        int j = i - 1;
        while (j >= 0 && (c[j] == ' ' || c[j] == '\t')) j--;
        return j < 0 || c[j] == '\n';
    }

    // ------------------------------------------------------------------ function finding
    static int matchBrace(String m, int open) {
        int depth = 0;
        for (int i = open; i < m.length(); i++) {
            char ch = m.charAt(i);
            if (ch == '{') depth++;
            else if (ch == '}' && --depth == 0) return i;
        }
        return m.length() - 1;               // unbalanced: take the rest
    }

    static final Set<String> NOT_A_NAME = Set.of("__attribute__", "throw", "noexcept", "decltype", "alignas",
        "__declspec", "requires", "sizeof", "if", "for", "while", "switch", "catch", "return",
        "void", "int", "char", "long", "short", "float", "double", "unsigned", "signed", "struct", "union",
        "enum", "const", "static");
    static final Set<String> CONTROL = Set.of("if", "for", "while", "switch", "else", "do", "catch", "return");
    static final Pattern CONTAINER = Pattern.compile("\\b(namespace|class|struct|union|extern)\\b");
    static final Pattern FIRST_WORD = Pattern.compile("^\\s*([A-Za-z_]+)");

    /** Name of the function if the text before '{' looks like a function header, else null. */
    static String functionName(String header) {
        Matcher fw = FIRST_WORD.matcher(header);
        if (fw.find() && CONTROL.contains(fw.group(1))) return null;
        int depth = 0;
        String name = null;
        for (int i = 0; i < header.length(); i++) {
            char ch = header.charAt(i);
            if (ch == '(') {
                if (depth == 0 && name == null) {
                    int j = i - 1;
                    while (j >= 0 && Character.isWhitespace(header.charAt(j))) j--;
                    int end = j + 1;
                    while (j >= 0 && (Character.isJavaIdentifierPart(header.charAt(j))
                            || header.charAt(j) == ':' || header.charAt(j) == '~')) j--;
                    String cand = header.substring(j + 1, end).replaceAll("^:+", "");
                    if (!cand.isEmpty() && !NOT_A_NAME.contains(cand) && !Character.isDigit(cand.charAt(0))) name = cand;
                }
                depth++;
            } else if (ch == ')') {
                depth--;
            } else if (ch == '=' && depth == 0 && name == null) {
                return null;                   // assignment or initializer, not a function
            }
        }
        return name;
    }

    record Span(int start, int end, String name) {}

    static List<Span> findFunctions(String m) {
        List<Span> out = new ArrayList<>();
        int n = m.length(), i = 0, headerStart = 0, containers = 0;
        while (i < n) {
            char ch = m.charAt(i);
            if (ch == ';') {
                headerStart = ++i;
            } else if (ch == '}') {
                if (containers > 0) containers--;
                headerStart = ++i;
            } else if (ch == '{') {
                String header = m.substring(headerStart, i);
                int end = matchBrace(m, i);
                String name = functionName(header);
                if (name != null) {
                    int start = headerStart;
                    while (start < i && Character.isWhitespace(m.charAt(start))) start++;
                    out.add(new Span(start, end, name));
                    headerStart = end + 1;
                    i = end + 1;
                } else if (header.indexOf('(') < 0 && CONTAINER.matcher(header).find()) {
                    containers++;
                    headerStart = ++i;
                } else {
                    i = end + 1;               // initializer / enum / unknown block: skip it
                }
            } else {
                i++;
            }
        }
        return out;
    }

    // ------------------------------------------------------------------ analysis
    static List<Func> analyse(String src) {
        String m = mask(src);
        int[] lineAt = new int[src.length() + 1];
        int line = 1;
        for (int i = 0; i < src.length(); i++) {
            lineAt[i] = line;
            if (src.charAt(i) == '\n') line++;
        }
        lineAt[src.length()] = line;
        List<Func> funcs = new ArrayList<>();
        for (Span sp : findFunctions(m)) {
            int endIdx = Math.min(sp.end() + 1, src.length());
            String code = src.substring(sp.start(), endIdx);
            String[] maskedLines = m.substring(sp.start(), endIdx).split("\n", -1);
            String[] origLines = code.split("\n", -1);
            int startLine = lineAt[sp.start()];
            List<Hit> hits = new ArrayList<>();
            for (int k = 0; k < maskedLines.length; k++) {
                for (Rule r : RULES) {
                    if (r.pattern().matcher(maskedLines[k]).find()) {
                        hits.add(new Hit(startLine + k, k + 1, r, origLines[k].strip()));
                    }
                }
            }
            funcs.add(new Func(sp.name(), startLine, startLine + origLines.length - 1, code, hits));
        }
        return funcs;
    }

    /** Rule scan of a whole text without splitting it into functions (used for batch evaluation). */
    static List<Hit> scanText(String src) {
        String[] maskedLines = mask(src).split("\n", -1);
        String[] origLines = src.split("\n", -1);
        List<Hit> hits = new ArrayList<>();
        for (int k = 0; k < maskedLines.length; k++) {
            for (Rule r : RULES) {
                if (r.pattern().matcher(maskedLines[k]).find()) {
                    hits.add(new Hit(k + 1, k + 1, r, origLines[k].strip()));
                }
            }
        }
        return hits;
    }

    static String hitsToJson(List<Hit> hits) {
        StringBuilder b = new StringBuilder("{\"hits\":[");
        for (int k = 0; k < hits.size(); k++) {
            Hit h = hits.get(k);
            if (k > 0) b.append(',');
            b.append("{\"line\":").append(h.line()).append(",\"id\":").append(q(h.rule().id()))
             .append(",\"severity\":").append(q(h.rule().severity())).append(",\"cwe\":").append(q(h.rule().cwe())).append('}');
        }
        return b.append("]}").toString();
    }

    // ------------------------------------------------------------------ JSON output
    static String q(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            switch (ch) {
                case '"' -> b.append("\\\"");
                case '\\' -> b.append("\\\\");
                case '\n' -> b.append("\\n");
                case '\r' -> b.append("\\r");
                case '\t' -> b.append("\\t");
                default -> {
                    if (ch < 0x20) b.append(String.format("\\u%04x", (int) ch));
                    else b.append(ch);
                }
            }
        }
        return b.append('"').toString();
    }

    static String toJson(List<Func> funcs) {
        StringBuilder b = new StringBuilder("{\"functions\":[");
        for (int i = 0; i < funcs.size(); i++) {
            Func f = funcs.get(i);
            if (i > 0) b.append(',');
            b.append("{\"name\":").append(q(f.name())).append(",\"startLine\":").append(f.startLine())
             .append(",\"endLine\":").append(f.endLine()).append(",\"code\":").append(q(f.code()))
             .append(",\"rules\":[");
            for (int k = 0; k < f.hits().size(); k++) {
                Hit h = f.hits().get(k);
                if (k > 0) b.append(',');
                b.append("{\"line\":").append(h.line()).append(",\"relLine\":").append(h.relLine())
                 .append(",\"id\":").append(q(h.rule().id())).append(",\"severity\":").append(q(h.rule().severity()))
                 .append(",\"cwe\":").append(q(h.rule().cwe())).append(",\"message\":").append(q(h.rule().message()))
                 .append(",\"text\":").append(q(h.text())).append('}');
            }
            b.append("]}");
        }
        return b.append("]}").toString();
    }

    // ------------------------------------------------------------------ main
    public static void main(String[] args) throws IOException {
        if (args.length >= 2 && args[0].equals("--file")) {
            String src = Files.readString(Path.of(args[1]), StandardCharsets.UTF_8);
            System.out.println(toJson(analyse(src)));
            return;
        }
        int port = args.length > 0 ? Integer.parseInt(args[0]) : 8080;
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", port), 0);
        server.createContext("/health", ex -> {
            byte[] body = "{\"status\":\"ok\"}".getBytes(StandardCharsets.UTF_8);
            ex.getResponseHeaders().add("Content-Type", "application/json");
            ex.sendResponseHeaders(200, body.length);
            ex.getResponseBody().write(body);
            ex.close();
        });
        server.createContext("/analyze", ex -> {
            try {
                if (!ex.getRequestMethod().equalsIgnoreCase("POST")) {
                    ex.sendResponseHeaders(405, -1);
                    return;
                }
                byte[] in = ex.getRequestBody().readNBytes(2_000_000);
                byte[] body = toJson(analyse(new String(in, StandardCharsets.UTF_8))).getBytes(StandardCharsets.UTF_8);
                ex.getResponseHeaders().add("Content-Type", "application/json; charset=utf-8");
                ex.sendResponseHeaders(200, body.length);
                ex.getResponseBody().write(body);
            } catch (RuntimeException e) {
                byte[] body = ("{\"error\":" + q(String.valueOf(e)) + "}").getBytes(StandardCharsets.UTF_8);
                ex.sendResponseHeaders(500, body.length);
                ex.getResponseBody().write(body);
            } finally {
                ex.close();
            }
        });
        server.createContext("/scan", ex -> {
            try {
                if (!ex.getRequestMethod().equalsIgnoreCase("POST")) {
                    ex.sendResponseHeaders(405, -1);
                    return;
                }
                byte[] in = ex.getRequestBody().readNBytes(2_000_000);
                byte[] body = hitsToJson(scanText(new String(in, StandardCharsets.UTF_8))).getBytes(StandardCharsets.UTF_8);
                ex.getResponseHeaders().add("Content-Type", "application/json; charset=utf-8");
                ex.sendResponseHeaders(200, body.length);
                ex.getResponseBody().write(body);
            } catch (RuntimeException e) {
                byte[] body = ("{\"error\":" + q(String.valueOf(e)) + "}").getBytes(StandardCharsets.UTF_8);
                ex.sendResponseHeaders(500, body.length);
                ex.getResponseBody().write(body);
            } finally {
                ex.close();
            }
        });
        server.start();
        System.out.println("VulnBackend listening on http://127.0.0.1:" + port);
    }
}
