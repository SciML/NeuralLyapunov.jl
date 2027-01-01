using Test, Documenter, NeuralLyapunovProblemLibrary

println("Running doctests for NeuralLyapunovProblemLibrary")

DocMeta.setdocmeta!(
    NeuralLyapunovProblemLibrary,
    :DocTestSetup,
    quote
        using NeuralLyapunovProblemLibrary
        using ModelingToolkit: @named, mtkcompile, ODEProblem
    end;
    recursive = true
)

doctest(NeuralLyapunovProblemLibrary; manual = false)
