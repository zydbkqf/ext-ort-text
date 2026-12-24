<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * ONNX model head (GrammarChecker). Wraps a core Session and shared Tokenizer.
 */
final class GrammarChecker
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
    public function checkIds(array $batch, ?array $options = null): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }

    /**
     * @return array<string, mixed>
     */
    public function check(string $text): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
