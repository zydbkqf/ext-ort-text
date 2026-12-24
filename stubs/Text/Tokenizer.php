<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * Rule-based text head (Tokenizer). Loads its own dictionary or model asset.
 */
final class Tokenizer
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
     * @return array{ids: array<int, int>, tokens: array<int, string>, offsets: array<int, array{start: int, end: int}>, wordIds: array<int, int>, specialMask: array<int, bool>}
     */
    public function encode(string $text, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return string
     */
    public function decode(array $ids, ?array $options = null): string
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return int
     */
    public function vocabSize(): int
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
