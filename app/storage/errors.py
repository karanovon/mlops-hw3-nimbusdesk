class StorageError(RuntimeError):
    def __init__(self, status_code, code):
        self.status_code = status_code
        self.code = code
        super().__init__(code)
