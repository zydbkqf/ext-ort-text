<?php
/**
 * Shared helpers for the optional real-model PHPTs.
 *
 * Lives under fixtures/ (not tests/ root) because `phpize --clean` removes every
 * tests/*.php file. Real weights live in the git-ignored real-backlog/ tree.
 * This module reads the tracked manifest (real-model-manifest.json) that pins
 * each asset's sha256. Missing assets SKIP the PHPT; a present-but-mismatched
 * asset fails loudly so a swapped model version cannot silently reuse stale
 * expectations.
 *
 * The tracked manifest ships with the source, so a missing or corrupt manifest,
 * a missing model entry/field, or a malformed sha256 is a test-infrastructure
 * error that FAILS the PHPT. Only the model weight file being absent is the
 * optional-asset condition that SKIPs; a missing tokenizer or config FAILs.
 *
 * No mbstring dependency: the UTF-16 code-unit length is decoded from UTF-8 bytes
 * with the same surrogate-pair rule the extension uses.
 */

function rm_fixture_root(): string
{
    return __DIR__;
}

function rm_manifest(): array
{
    static $cache = null;
    if ($cache !== null) {
        return $cache;
    }
    $path = rm_fixture_root() . '/real-model-manifest.json';
    if (!is_file($path)) {
        throw new RuntimeException("real-fixture: manifest missing at $path");
    }
    $decoded = json_decode(file_get_contents($path), true);
    if (!is_array($decoded)) {
        throw new RuntimeException("real-fixture: manifest JSON invalid at $path");
    }
    $cache = $decoded;
    return $cache;
}

/** Allowed asset roles. `labels` carries a dependency parser's rel/pos vocabulary file;
 *  `encoder`/`decoder` carry the Rewriter's two seq2seq graphs. */
const RM_ROLES = ['model', 'config', 'tokenizer', 'labels', 'encoder', 'decoder'];

/**
 * Reject absolute paths and `..` traversal segments; the manifest paths must be
 * relative to the fixture root. Throws (FAIL) on a non-relative or unsafe path.
 */
function rm_assert_safe_path(string $model, string $role, $path): void
{
    if (!is_string($path) || $path === '') {
        throw new RuntimeException("real-fixture: manifest entry $model/$role path must be a non-empty string");
    }
    if ($path[0] === '/' || str_starts_with($path, '\\\\') || preg_match('/^[A-Za-z]:/', $path)) {
        throw new RuntimeException("real-fixture: manifest entry $model/$role path must be relative: $path");
    }
    if (strpos($path, '\\') !== false) {
        throw new RuntimeException("real-fixture: manifest entry $model/$role path must use forward slashes: $path");
    }
    foreach (explode('/', $path) as $segment) {
        if ($segment === '..' || $segment === '') {
            throw new RuntimeException("real-fixture: manifest entry $model/$role path has a traversal or empty segment: $path");
        }
    }
}

/**
 * Validate one manifest entry: role is allowed, path is a safe non-empty
 * relative string, required path/sha256 are present, and the sha256 is a
 * 64-char lowercase hex string. Returns the absolute asset path. Throws (FAIL)
 * on a malformed entry.
 */
function rm_assert_entry(string $model, string $role, $asset): string
{
    if (!in_array($role, RM_ROLES, true)) {
        throw new RuntimeException("real-fixture: manifest entry $model/$role has an unknown role");
    }
    if (!is_array($asset)) {
        throw new RuntimeException("real-fixture: manifest entry $model/$role must be an array");
    }
    if (!isset($asset['path'], $asset['sha256'])) {
        throw new RuntimeException("real-fixture: manifest entry $model/$role missing path or sha256");
    }
    rm_assert_safe_path($model, $role, $asset['path']);
    if (!is_string($asset['sha256']) || !preg_match('/^[0-9a-f]{64}$/', $asset['sha256'])) {
        throw new RuntimeException("real-fixture: manifest entry $model/$role sha256 is not a 64-char hex string");
    }
    return rm_fixture_root() . '/' . $asset['path'];
}

/**
 * True when the model weight exists on disk (SKIPIF probe). The manifest,
 * entries, roles and paths are all validated first. A missing model weight
 * means the whole optional fixture is absent, so the PHPT SKIPs and the
 * companion tokenizer/config are not probed. When the weight is present, a
 * missing tokenizer or config throws (FAIL) rather than silently skipping.
 */
function rm_assets_present(string $model): bool
{
    $manifest = rm_manifest();
    if (!isset($manifest[$model]['assets']) || !is_array($manifest[$model]['assets'])) {
        throw new RuntimeException("real-fixture: manifest has no '$model' assets entry");
    }
    $present = [];
    $modelPresent = false;
    foreach ($manifest[$model]['assets'] as $role => $asset) {
        $abs = rm_assert_entry($model, $role, $asset);
        $present[$role] = is_file($abs);
        if ($role === 'model' || $role === 'encoder') {
            $modelPresent = $present[$role];
        }
    }
    if (!$modelPresent) {
        return false;
    }
    foreach ($present as $role => $ok) {
        if (!$ok) {
            $path = $manifest[$model]['assets'][$role]['path'];
            throw new RuntimeException("real-fixture: required $model/$role missing at $path");
        }
    }
    return true;
}

/**
 * Verify every declared asset exists and its sha256 matches the manifest.
 * Returns a map of asset role => absolute path. Throws on a missing or
 * mismatched asset; the caller lets that abort the PHPT rather than skipping.
 */
function rm_verify(string $model): array
{
    $manifest = rm_manifest();
    if (!isset($manifest[$model]['assets']) || !is_array($manifest[$model]['assets'])) {
        throw new RuntimeException("real-fixture: unknown model '$model'");
    }
    $resolved = [];
    foreach ($manifest[$model]['assets'] as $role => $asset) {
        $abs = rm_assert_entry($model, $role, $asset);
        if (!is_file($abs)) {
            throw new RuntimeException("real-fixture: missing $model/$role at {$asset['path']}");
        }
        $actual = hash_file('sha256', $abs);
        if (!hash_equals($asset['sha256'], $actual)) {
            throw new RuntimeException(
                "real-fixture: sha256 mismatch for $model/$role ({$asset['path']}): "
                . "expected {$asset['sha256']}, got $actual"
            );
        }
        $resolved[$role] = $abs;
    }
    return $resolved;
}

/** UTF-16 code-unit count of a UTF-8 string; surrogate pairs count as two. */
function rm_utf16_length(string $text): int
{
    $units = 0;
    $len = strlen($text);
    $i = 0;
    while ($i < $len) {
        $b = ord($text[$i]);
        if ($b < 0x80) {
            $cp = $b;
            $step = 1;
        } elseif (($b & 0xE0) === 0xC0) {
            $cp = $b & 0x1F;
            $step = 2;
        } elseif (($b & 0xF0) === 0xE0) {
            $cp = $b & 0x0F;
            $step = 3;
        } elseif (($b & 0xF8) === 0xF0) {
            $cp = $b & 0x07;
            $step = 4;
        } else {
            break;
        }
        for ($k = 1; $k < $step; $k++) {
            if ($i + $k >= $len) {
                break 2;
            }
            $cb = ord($text[$i + $k]);
            if (($cb & 0xC0) !== 0x80) {
                break 2;
            }
            $cp = ($cp << 6) | ($cb & 0x3F);
        }
        $units += $cp > 0xFFFF ? 2 : 1;
        $i += $step;
    }
    return $units;
}

/** True for a finite probability in (0, 1]. */
function rm_probability($score): bool
{
    return is_finite($score) && $score > 0.0 && $score <= 1.0;
}
