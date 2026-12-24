<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * Rule-based text head (SentenceSegmenter). Loads its own dictionary or model asset.
 */
final class SentenceSegmenter
{
    /**
     * @param array<string, mixed> $config
     */
    public function load(array $config): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    public function isLoaded(): bool
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    public function unload(): void
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<int, array<string, mixed>>
     */
    public function segment(array $texts): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<int, string>
     */
    public function availableBuiltinLanguages(): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
