from engine.providers import Provider, provider


@provider("images", "none", "No AI images (drawn background)", "Instant and free: brand gradient, glow and particles behind the animated text.")
class NoImages(Provider):
    def start(self, scenes, folder, run_id): return None
    def poll(self, state, folder): return "done"
