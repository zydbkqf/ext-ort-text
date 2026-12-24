<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * Static build-time component and capability report for the ort_text extension.
 */
final class OnnxText
{
    /**
     * @return array<int, string> Compile-time backends this build linked in.
     */
    public static function availableComponents(): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<string, mixed> Per-feature capability report for this build.
     */
    public static function capabilities(): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}