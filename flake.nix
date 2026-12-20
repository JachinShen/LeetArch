{
  description = "LeetArch: <= 1M parameter CPU-cache-friendly neural architecture OJ";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      supportedSystems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in {
      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          py = pkgs.python3.withPackages (ps: with ps; [
            numpy
            pytest
          ]);
        in {
          default = pkgs.mkShell {
            packages = [ py ];

            OMP_NUM_THREADS = "1";
            OPENBLAS_NUM_THREADS = "1";
            MKL_NUM_THREADS = "1";

            shellHook = ''
              echo "LeetArch dev shell ready ($(python3 --version))"
              echo "  pytest tests/test_leetarch_oj.py -v"
              echo "  python3 leetarch.py audit submissions/solution.py"
              echo "  python3 leetarch.py submit submissions/solution.py --fast"
            '';
          };
        });
    };
}
