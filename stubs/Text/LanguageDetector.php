<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * Rule-based text head (LanguageDetector). Loads its own dictionary or model asset.
 */
final class LanguageDetector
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
     * @return array<string, mixed>
     */
    public function detect(string $text, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<int, array<string, mixed>>
     */
    public function detectSentences(string $text, array $segments, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
