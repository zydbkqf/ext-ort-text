<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * ONNX model head (Encoder). Wraps a core Session and shared Tokenizer.
 */
final class Encoder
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
    public function encodeIds(array $batch, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<int, array<string, mixed>>
     */
    public function encode(array $texts, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return float Cosine similarity score in [-1, 1].
     */
    public function similarity(string $a, string $b, ?array $options = null): float
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
