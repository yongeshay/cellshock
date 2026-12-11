from engine.providers import Provider, provider


@provider("clips", "none", "No AI video clips", "Stills with camera moves only.")
class NoClips(Provider):
    def start(self, scenes, folder, run_id): return None
    def poll(self, state, folder): return "done"
