<?php declare(strict_types=1);

namespace OnnxRuntime\Text;

/**
 * ONNX model head (DependencyParser). Wraps a core Session and shared Tokenizer.
 */
final class DependencyParser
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
    public function parse(array $texts): array
    {
        throw new \Error('Extension "ort_text" is not loaded.');
    }
}
