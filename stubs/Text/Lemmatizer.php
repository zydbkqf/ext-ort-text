<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * Rule-based text head (Lemmatizer). Loads its own dictionary or model asset.
 */
final class Lemmatizer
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
    public function lemmatize(string $text): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function indexInfo(): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
