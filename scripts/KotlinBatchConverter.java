import com.kazumaproject.engine.KanaKanjiEngine;
import com.kazumaproject.engine.LatticeSegment;
import com.kazumaproject.ngram.PackedStandaloneUnigramDictionary;
import com.kazumaproject.ngram.PackedSystemNgramDictionary;
import com.kazumaproject.ngram.PackedSystemUnigramDictionary;
import com.kazumaproject.viterbi.ScoredCandidate;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Enumeration;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.zip.ZipEntry;
import java.util.zip.ZipFile;
import java.util.zip.ZipInputStream;

/**
 * High-throughput batch N-best CLI wrapper around KazumaProject/kotlin-kana-kanji-converter.
 *
 * Usage:
 *   java -Xmx4g -cp ... KotlinBatchConverter \
 *     --archive japanese_keyboard_dictionary_assets.zip \
 *     --category all \
 *     --input unique_readings.txt \
 *     --output reading_to_nbest.jsonl \
 *     --top-k 10 \
 *     --threads 6
 */
public final class KotlinBatchConverter {

    private static final String ASSET_ROOT = "app/src/main/assets";

    public static void main(String[] args) throws Exception {
        String inputPath = null;
        String outputPath = null;
        String archivePath = null;
        String category = "all";
        int topK = 10;
        int threads = Math.min(Runtime.getRuntime().availableProcessors(), 6);
        boolean withScores = false;
        boolean latticeSegments = false;
        boolean latticeSausage = false;
        int maxSegLen = 14;
        long pruneMargin = 7500L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--input":
                    inputPath = args[++i];
                    break;
                case "--output":
                    outputPath = args[++i];
                    break;
                case "--top-k":
                case "--count":
                    topK = Integer.parseInt(args[++i]);
                    break;
                case "--archive":
                    archivePath = args[++i];
                    break;
                case "--category":
                    category = args[++i];
                    break;
                case "--threads":
                    threads = Math.max(1, Integer.parseInt(args[++i]));
                    break;
                case "--with-scores":
                    withScores = true;
                    break;
                case "--lattice-segments":
                    latticeSegments = true;
                    break;
                case "--lattice-sausage":
                    latticeSausage = true;
                    break;
                case "--max-seg-len":
                    maxSegLen = Math.max(4, Integer.parseInt(args[++i]));
                    break;
                case "--prune-margin":
                    pruneMargin = Math.max(500L, Long.parseLong(args[++i]));
                    break;
                default:
                    throw new IllegalArgumentException("Unknown argument: " + args[i]);
            }
        }

        if (inputPath == null || outputPath == null || archivePath == null) {
            System.err.println(
                "Usage: KotlinBatchConverter --archive <zip> --input <readings.txt> "
                    + "--output <nbest.jsonl> [--top-k 10] [--category all|system] [--threads 6]"
            );
            System.exit(2);
        }

        File archiveFile = new File(archivePath);
        if (!archiveFile.isFile()) {
            throw new IllegalArgumentException("Archive ZIP not found: " + archivePath);
        }

        List<String> readings = readLines(Path.of(inputPath));
        System.err.printf(
            "[kotlin-batch] Loaded %d readings; extracting %s (category=%s)...%n",
            readings.size(),
            archiveFile.getName(),
            category
        );

        long loadStart = System.nanoTime();
        Path tempDir = Files.createTempDirectory("kotlin-ime-batch-");
        try {
            KanaKanjiEngine engine = buildEngineFromArchive(archiveFile, category, tempDir.toFile());
            // Warm up lazy SuccinctBitVector caches on the main thread before concurrent queries.
            engine.nBestPath("はし", topK);
            double loadSec = (System.nanoTime() - loadStart) / 1e9;
            System.err.printf(
                "[kotlin-batch] Engine ready in %.2fs. Converting %d readings with %d threads (top_k=%d)...%n",
                loadSec,
                readings.size(),
                threads,
                topK
            );

            Path outPath = Path.of(outputPath).toAbsolutePath();
            Path parent = outPath.getParent();
            if (parent != null && !Files.isDirectory(parent)) {
                Files.createDirectories(parent);
            }

            long convStart = System.nanoTime();
            int errorCount = 0;
            final int finalTopK = topK;
            final boolean finalWithScores = withScores;
            final boolean finalLatticeSegments = latticeSegments;
            final boolean finalLatticeSausage = latticeSausage;
            final int finalMaxSegLen = maxSegLen;
            final long finalPruneMargin = pruneMargin;

            ExecutorService pool = Executors.newFixedThreadPool(threads);
            try (BufferedWriter writer = Files.newBufferedWriter(outPath, StandardCharsets.UTF_8)) {
                int batchSize = 1000;
                int total = readings.size();
                for (int offset = 0; offset < total; offset += batchSize) {
                    int end = Math.min(offset + batchSize, total);
                    List<Callable<String>> tasks = new ArrayList<>(end - offset);
                    for (int idx = offset; idx < end; idx++) {
                        final String reading = readings.get(idx);
                        tasks.add(() -> formatReadingJson(
                            engine, reading, finalTopK, finalWithScores,
                            finalLatticeSegments, finalLatticeSausage, finalMaxSegLen, finalPruneMargin
                        ));
                    }
                    List<Future<String>> futures = pool.invokeAll(tasks);
                    for (Future<String> future : futures) {
                        String line = future.get();
                        if (line == null) {
                            errorCount++;
                            continue;
                        }
                        writer.write(line);
                        writer.newLine();
                    }
                    if (end % 5000 == 0 || end == total) {
                        double elapsed = (System.nanoTime() - convStart) / 1e9;
                        double rate = elapsed > 0 ? end / elapsed : 0.0;
                        System.err.printf(
                            "[kotlin-batch] %d/%d (%.1f%%) | %.0f readings/s | elapsed=%.1fs | errors=%d%n",
                            end,
                            total,
                            (100.0 * end) / Math.max(1, total),
                            rate,
                            elapsed,
                            errorCount
                        );
                    }
                }
            } finally {
                pool.shutdownNow();
            }
        } finally {
            deleteRecursively(tempDir.toFile());
        }
    }

    private static String formatReadingJson(
        KanaKanjiEngine engine,
        String reading,
        int topK,
        boolean withScores,
        boolean latticeSegments,
        boolean latticeSausage,
        int maxSegLen,
        long pruneMargin
    ) {
        try {
            if (latticeSegments || latticeSausage) {
                List<LatticeSegment> segs = latticeSausage
                    ? engine.prunedLatticeSausage(reading, topK, pruneMargin, maxSegLen)
                    : engine.latticeSegmentedNBest(reading, topK, maxSegLen);
                StringBuilder sb = new StringBuilder(512);
                sb.append("{\"reading\":");
                appendJsonString(sb, reading);
                sb.append(",\"segments\":[");
                for (int s = 0; s < segs.size(); s++) {
                    if (s > 0) sb.append(',');
                    LatticeSegment seg = segs.get(s);
                    sb.append("{\"reading\":");
                    appendJsonString(sb, seg.getReading());
                    sb.append(",\"top1\":");
                    appendJsonString(sb, seg.getTop1());
                    sb.append(",\"candidates\":[");
                    List<ScoredCandidate> scs = seg.getCandidates();
                    for (int i = 0; i < scs.size(); i++) {
                        if (i > 0) sb.append(',');
                        appendJsonString(sb, scs.get(i).getText());
                    }
                    sb.append("],\"costs\":[");
                    for (int i = 0; i < scs.size(); i++) {
                        if (i > 0) sb.append(',');
                        sb.append(scs.get(i).getCost());
                    }
                    sb.append("]}");
                }
                sb.append("]}");
                return sb.toString();
            }

            if (!withScores) {
                List<String> candidates = engine.nBestPath(reading, topK);
                StringBuilder sb = new StringBuilder(128);
                sb.append("{\"reading\":");
                appendJsonString(sb, reading);
                sb.append(",\"candidates\":[");
                for (int i = 0; i < candidates.size(); i++) {
                    if (i > 0) {
                        sb.append(',');
                    }
                    appendJsonString(sb, candidates.get(i));
                }
                sb.append("]}");
                return sb.toString();
            }

            List<ScoredCandidate> scored = engine.nBestScoredPaths(reading, topK);
            StringBuilder sb = new StringBuilder(192);
            sb.append("{\"reading\":");
            appendJsonString(sb, reading);
            sb.append(",\"candidates\":[");
            for (int i = 0; i < scored.size(); i++) {
                if (i > 0) {
                    sb.append(',');
                }
                appendJsonString(sb, scored.get(i).getText());
            }
            sb.append("],\"costs\":[");
            for (int i = 0; i < scored.size(); i++) {
                if (i > 0) {
                    sb.append(',');
                }
                sb.append(scored.get(i).getCost());
            }
            sb.append("],\"dict_flags\":[");
            for (int i = 0; i < scored.size(); i++) {
                if (i > 0) {
                    sb.append(',');
                }
                sb.append(scored.get(i).getMatchedBySystemDictionary() ? '1' : '0');
            }
            sb.append("]}");
            return sb.toString();
        } catch (Throwable t) {
            return null;
        }
    }

    private static List<String> readLines(Path path) throws IOException {
        List<String> result = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                String trimmed = line.trim();
                if (!trimmed.isEmpty()) {
                    result.add(trimmed);
                }
            }
        }
        return result;
    }

    private static KanaKanjiEngine buildEngineFromArchive(
        File archive,
        String category,
        File directory
    ) throws IOException {
        List<String> additionalDirs = new ArrayList<>();
        try (ZipFile zip = new ZipFile(archive)) {
            String categoryPath =
                ("system".equals(category) || "all".equals(category))
                    ? "system"
                    : "categories/" + category;

            for (String fileName : new String[] {"yomi.dat", "tango.dat", "token.dat"}) {
                extractSingleFile(
                    zip,
                    ASSET_ROOT + "/" + categoryPath + "/" + fileName + ".zip",
                    fileName,
                    new File(directory, fileName)
                );
            }

            if ("all".equals(category)) {
                List<String> categoryIds = new ArrayList<>();
                Enumeration<? extends ZipEntry> entries = zip.entries();
                String prefix = ASSET_ROOT + "/categories/";
                String suffix = "/yomi.dat.zip";
                while (entries.hasMoreElements()) {
                    String name = entries.nextElement().getName();
                    if (name.startsWith(prefix) && name.endsWith(suffix)) {
                        categoryIds.add(name.substring(prefix.length(), name.length() - suffix.length()));
                    }
                }
                Collections.sort(categoryIds);
                for (String id : categoryIds) {
                    File target = new File(directory, "categories/" + id);
                    if (!target.mkdirs() && !target.isDirectory()) {
                        throw new IOException("Failed to create category directory: " + target);
                    }
                    for (String name : new String[] {"yomi.dat", "tango.dat", "token.dat"}) {
                        extractSingleFile(
                            zip,
                            ASSET_ROOT + "/categories/" + id + "/" + name + ".zip",
                            name,
                            new File(target, name)
                        );
                    }
                    additionalDirs.add(target.getPath());
                }
            }

            extractSingleFile(
                zip,
                ASSET_ROOT + "/connectionId.dat.zip",
                "connectionId.dat",
                new File(directory, "connectionId.dat")
            );
            copyAsset(zip, ASSET_ROOT + "/pos_table.dat", new File(directory, "pos_table.dat"));
            for (String fileName :
                new String[] {
                    "system_ngram.dat",
                    "system_ngram_unigram.dat",
                    "system_ngram_standalone_unigram.dat"
                }) {
                copyAsset(zip, ASSET_ROOT + "/ngram/" + fileName, new File(directory, fileName));
            }
        }

        KanaKanjiEngine engine = new KanaKanjiEngine(
            PackedSystemNgramDictionary.Companion.fromFile(new File(directory, "system_ngram.dat")),
            PackedSystemUnigramDictionary.Companion.fromFile(new File(directory, "system_ngram_unigram.dat")),
            PackedStandaloneUnigramDictionary.Companion.fromFile(
                new File(directory, "system_ngram_standalone_unigram.dat")
            )
        );
        engine.buildEngineFromResourceDirectory(directory.getPath(), 1, additionalDirs);
        return engine;
    }

    private static void copyAsset(ZipFile zip, String assetPath, File destination) throws IOException {
        ZipEntry entry = zip.getEntry(assetPath);
        if (entry == null || entry.isDirectory() || entry.getSize() <= 0) {
            throw new IOException("Missing or empty dictionary asset: " + assetPath);
        }
        try (InputStream in = zip.getInputStream(entry);
             OutputStream out = Files.newOutputStream(destination.toPath())) {
            in.transferTo(out);
        }
    }

    private static void extractSingleFile(
        ZipFile zip,
        String assetPath,
        String expectedName,
        File destination
    ) throws IOException {
        ZipEntry entry = zip.getEntry(assetPath);
        if (entry == null || entry.isDirectory() || entry.getSize() <= 0) {
            throw new IOException("Missing or empty dictionary asset: " + assetPath);
        }
        try (ZipInputStream nested = new ZipInputStream(zip.getInputStream(entry))) {
            ZipEntry first = nested.getNextEntry();
            if (first == null || !expectedName.equals(first.getName())) {
                throw new IOException("Unexpected nested entry in " + assetPath);
            }
            try (OutputStream out = Files.newOutputStream(destination.toPath())) {
                nested.transferTo(out);
            }
        }
    }

    private static void appendJsonString(StringBuilder sb, String value) {
        sb.append('"');
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '"':
                    sb.append("\\\"");
                    break;
                case '\\':
                    sb.append("\\\\");
                    break;
                case '\b':
                    sb.append("\\b");
                    break;
                case '\f':
                    sb.append("\\f");
                    break;
                case '\n':
                    sb.append("\\n");
                    break;
                case '\r':
                    sb.append("\\r");
                    break;
                case '\t':
                    sb.append("\\t");
                    break;
                default:
                    if (c < 0x20) {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                    break;
            }
        }
        sb.append('"');
    }

    private static void deleteRecursively(File file) {
        if (file == null || !file.exists()) {
            return;
        }
        File[] children = file.listFiles();
        if (children != null) {
            for (File child : children) {
                deleteRecursively(child);
            }
        }
        file.delete();
    }
}
