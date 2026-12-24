<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * ONNX model head (Pos). Wraps a core Session and shared Tokenizer.
 */
final class Pos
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
    public function tagIds(array $batch, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<int, array<string, mixed>>
     */
    public function tag(array $texts): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
